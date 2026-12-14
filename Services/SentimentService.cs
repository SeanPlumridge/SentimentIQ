using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Calibrators;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using SentimentIQ.Models;

namespace SentimentIQ.Services;

// Training and continued-training approach adapted from David Russell's ML.NET course
// examples and Microsoft Learn:
// https://learn.microsoft.com/en-us/dotnet/machine-learning/tutorials/sentiment-analysis
// https://learn.microsoft.com/en-us/dotnet/machine-learning/how-to-guides/retrain-model-ml-net
public class SentimentService : ISentimentService
{
    private readonly MLContext _mlContext = new(seed: 42);
    private readonly SentimentSessionStore _store;
    private readonly List<SentimentData> _feedback = new();

    private IDataView? _trainingData;
    private IDataView? _testingData;
    private ITransformer? _preprocessor;
    private ITransformer? _baselineModel;
    private ITransformer? _model;
    private LinearBinaryModelParameters? _baselineParameters;
    private LinearBinaryModelParameters? _currentParameters;
    private string _datasetFingerprint = "";
    private string _trainingFingerprint = "";
    private string _testingFingerprint = "";

    public SentimentService()
    {
        _store = new SentimentSessionStore(_mlContext);
    }

    public int TrainingCount { get; private set; }
    public int TestingCount { get; private set; }
    public int WeightCount => _currentParameters?.Weights.Count ?? 0;
    public float Bias => _currentParameters?.Bias ?? 0f;
    public float BaselineBias => _baselineParameters?.Bias ?? 0f;
    public bool IsTrained => _model != null;
    public bool RestoredSession { get; private set; }
    public string? LastFeedbackComment => _feedback.LastOrDefault()?.SentimentText;
    public bool LastFeedbackSentiment => _feedback.LastOrDefault()?.Sentiment ?? false;
    public RetrainingResult? LastRetraining { get; private set; }

    // Load a saved model if available; otherwise fit and save the first baseline.
    public CalibratedBinaryClassificationMetrics Initialize()
    {
        PrepareData();
        if (!_store.Exists)
            return TrainBaseline();

        try
        {
            var saved = _store.Load(_datasetFingerprint, _trainingFingerprint, _testingFingerprint);
            ValidateFeedback(saved.Feedback);

            var baselineParameters = ExtractParameters(saved.BaselineModel);
            var currentParameters = ExtractParameters(saved.CurrentModel);
            var baselineMetrics = EvaluateModel(saved.BaselineModel);
            var currentMetrics = EvaluateModel(saved.CurrentModel);

            // Ensure that the saved feature space still matches both linear predictors.
            var transformedSchema = saved.Preprocessor.Transform(_trainingData!).Schema;
            if (transformedSchema.GetColumnOrNull("Features")?.Type is not VectorDataViewType features ||
                features.Size != baselineParameters.Weights.Count ||
                features.Size != currentParameters.Weights.Count)
            {
                throw new InvalidDataException("Saved model feature dimensions do not match.");
            }

            RetrainingResult? restoredResult = null;
            if (saved.Feedback.Count > 0)
            {
                var before = saved.Metadata.LastPredictionBefore
                    ?? throw new InvalidDataException("Saved prediction history is missing.");
                double accuracyBefore = saved.Metadata.LastAccuracyBefore
                    ?? throw new InvalidDataException("Saved accuracy history is missing.");
                var lastFeedback = saved.Feedback[^1];
                restoredResult = CompareParameters(baselineParameters, currentParameters,
                    saved.Feedback.Count, accuracyBefore, currentMetrics.Accuracy,
                    before, PredictWithModel(saved.CurrentModel, lastFeedback.SentimentText));
            }
            else if (saved.Metadata.LastPredictionBefore != null ||
                     saved.Metadata.LastAccuracyBefore != null)
            {
                throw new InvalidDataException("Saved feedback history is inconsistent.");
            }

            // Activate only after successfully loading and checking the entire session.
            _preprocessor = saved.Preprocessor;
            _baselineModel = saved.BaselineModel;
            _model = saved.CurrentModel;
            _baselineParameters = baselineParameters;
            _currentParameters = currentParameters;
            _feedback.Clear();
            _feedback.AddRange(saved.Feedback);
            LastRetraining = restoredResult;
            RestoredSession = true;
            return baselineMetrics;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                "Could not restore the saved learning session. The saved file was not changed. " +
                "Use Reset learning to deliberately start a fresh session.\n\n" + ex.Message, ex);
        }
    }

    // Load the dataset, split into training and testing, and compute fingerprints for session validation.
    private void PrepareData()
    {
        if (_trainingData != null && _testingData != null) return;

        string path = Path.Combine(AppContext.BaseDirectory, "Data", "sentiment-data.tsv");
        using (var file = File.OpenRead(path))
            _datasetFingerprint = Convert.ToHexString(SHA256.HashData(file));

        IDataView data = SentimentDataLoader.LoadData(_mlContext);
        var split = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);
        var train = ReadRecords(split.TrainSet);
        var test = ReadRecords(split.TestSet);
        if (train.Count == 0 || test.Count == 0)
            throw new InvalidDataException("Both training and testing data are required.");

        // Check exact ordered membership on restore, not just the row counts.
        _trainingFingerprint = Fingerprint(train);
        _testingFingerprint = Fingerprint(test);
        _trainingData = split.TrainSet;
        _testingData = split.TestSet;
        TrainingCount = train.Count;
        TestingCount = test.Count;
    }

    // Convert an IDataView to a list of strongly typed records for fingerprinting and validation.
    private List<SentimentData> ReadRecords(IDataView data) =>
        _mlContext.Data.CreateEnumerable<SentimentData>(data, false).ToList();

    // Compute a SHA256 fingerprint of the dataset for session validation.
    private static string Fingerprint(List<SentimentData> rows) =>
        Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(rows)));

    // Train a new baseline model and save it to the session store.
    public CalibratedBinaryClassificationMetrics TrainBaseline()
    {
        PrepareData();
        IDataView trainingData = _trainingData!;

        // Preserve the same trainer, split, seed and text preprocessing as Stage 3.
        var preprocessor = _mlContext.Transforms.Text.FeaturizeText(
            outputColumnName: "Features",
            inputColumnName: nameof(SentimentData.SentimentText)).Fit(trainingData);
        var predictor = CreateTrainer().Fit(preprocessor.Transform(trainingData));
        ITransformer baseline = preprocessor.Append(predictor);
        var parameters = predictor.Model.SubModel;
        var metrics = EvaluateModel(baseline);

        // Commit before changing the active in-memory model.
        _store.Save(preprocessor, baseline, baseline, trainingData.Schema,
            CreateMetadata(), new List<SentimentData>());
        ActivateBaseline(preprocessor, baseline, parameters);
        return metrics;
    }

    // Explicit user action: restore the original trained model and clear feedback.
    // If a saved session could not load, fit a new baseline only after confirmation in the UI.
    public CalibratedBinaryClassificationMetrics ResetLearning()
    {
        if (_baselineModel == null || _preprocessor == null ||
            _baselineParameters == null || _trainingData == null)
            return TrainBaseline();

        var metrics = EvaluateModel(_baselineModel);
        _store.Save(_preprocessor, _baselineModel, _baselineModel, _trainingData.Schema,
            CreateMetadata(), new List<SentimentData>());
        ActivateBaseline(_preprocessor, _baselineModel, _baselineParameters);
        return metrics;
    }

    // Activate the baseline model and clear any feedback, without saving to disk.
    private void ActivateBaseline(ITransformer preprocessor, ITransformer baseline,
        LinearBinaryModelParameters parameters)
    {
        _preprocessor = preprocessor;
        _baselineModel = baseline;
        _model = baseline;
        _baselineParameters = parameters;
        _currentParameters = parameters;
        _feedback.Clear();
        LastRetraining = null;
        RestoredSession = false;
    }

    // Create a new session metadata object for saving the current state.
    private SessionMetadata CreateMetadata() => new()
    {
        DatasetFingerprint = _datasetFingerprint,
        TrainingFingerprint = _trainingFingerprint,
        TestingFingerprint = _testingFingerprint
    };

    // Create a new logistic regression trainer with L2 regularization only.
    private LbfgsLogisticRegressionBinaryTrainer CreateTrainer() =>
        _mlContext.BinaryClassification.Trainers.LbfgsLogisticRegression(
            labelColumnName: "Label", featureColumnName: "Features",
            l1Regularization: 0f, l2Regularization: 1f);

    // Saved combined models contain a transformer chain ending in the trained predictor.
    private static LinearBinaryModelParameters ExtractParameters(ITransformer model)
    {
        if (model is TransformerChain<ITransformer> chain)
            model = chain.LastTransformer;

        if (model is BinaryPredictionTransformer<
                CalibratedModelParametersBase<LinearBinaryModelParameters, PlattCalibrator>> predictor)
            return predictor.Model.SubModel;

        throw new InvalidDataException("The saved model is not a supported logistic regression predictor.");
    }

    // Evaluate the current model against the testing dataset.
    public CalibratedBinaryClassificationMetrics Evaluate() =>
        EvaluateModel(_model ?? throw new InvalidOperationException("Train the model first."));

    // Evaluate a specific model against the testing dataset.
    private CalibratedBinaryClassificationMetrics EvaluateModel(ITransformer model)
    {
        if (_testingData == null)
            throw new InvalidOperationException("Testing data is not available.");
        return _mlContext.BinaryClassification.Evaluate(
            model.Transform(_testingData), labelColumnName: "Label");
    }

    // Predict the sentiment of a single comment using the current model.
    public SentimentPrediction Predict(string comment) =>
        PredictWithModel(_model ?? throw new InvalidOperationException("Train the model first."), comment);

    // Predict the sentiment of a single comment using a specific model.
    private SentimentPrediction PredictWithModel(ITransformer model, string comment)
    {
        if (string.IsNullOrWhiteSpace(comment))
            throw new ArgumentException("Please enter a valid comment.", nameof(comment));

        // Disposing a temporary prediction engine must not dispose the shared model.
        using var engine = _mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(
            model, new PredictionEngineOptions { OwnsTransformer = false });
        return engine.Predict(new SentimentData { SentimentText = comment.Trim() });
    }

    // Validate that feedback does not duplicate any training/test record or earlier feedback.
    private void ValidateFeedback(List<SentimentData> feedback)
    {
        // Feedback may not duplicate any training/test record or earlier feedback.
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var row in ReadRecords(_trainingData!).Concat(ReadRecords(_testingData!)))
            seen.Add(row.SentimentText.Trim());
        foreach (var row in feedback)
        {
            if (row == null || string.IsNullOrWhiteSpace(row.SentimentText) ||
                !seen.Add(row.SentimentText.Trim()))
                throw new InvalidDataException("Saved feedback contains an empty or duplicate comment.");
        }
    }

    // Retrain the model with a single new comment and its correct sentiment label.
    public RetrainingResult Retrain(string comment, bool correctSentiment)
    {
        if (_model == null || _baselineModel == null || _preprocessor == null ||
            _trainingData == null || _testingData == null ||
            _baselineParameters == null || _currentParameters == null)
            throw new InvalidOperationException("Train the baseline model before retraining.");
        if (string.IsNullOrWhiteSpace(comment))
            throw new ArgumentException("Please enter a valid comment.", nameof(comment));

        comment = comment.Trim();
        bool Matches(SentimentData row) => string.Equals(row.SentimentText.Trim(), comment,
            StringComparison.OrdinalIgnoreCase);
        if (ReadRecords(_testingData).Any(Matches))
            throw new InvalidOperationException("This comment belongs to the testing dataset.");
        var trainingRecords = ReadRecords(_trainingData);
        if (trainingRecords.Concat(_feedback).Any(Matches))
            throw new InvalidOperationException("This comment already exists in the training data.");

        var before = Predict(comment);
        double accuracyBefore = Evaluate().Accuracy;
        var newRecord = new SentimentData { SentimentText = comment, Sentiment = correctSentiment };
        var updatedFeedback = _feedback.Append(newRecord).ToList();
        IDataView combinedData = _mlContext.Data.LoadFromEnumerable(trainingRecords.Concat(updatedFeedback));

        // Genuine continued training, with the original fixed feature mapping.
        var predictor = CreateTrainer().Fit(_preprocessor.Transform(combinedData), _currentParameters);
        var updatedParameters = predictor.Model.SubModel;
        ITransformer updatedModel = _preprocessor.Append(predictor);
        double accuracyAfter = EvaluateModel(updatedModel).Accuracy;
        var after = PredictWithModel(updatedModel, comment);
        var result = CompareParameters(_baselineParameters, updatedParameters, updatedFeedback.Count,
            accuracyBefore, accuracyAfter, before, after);

        var metadata = CreateMetadata();
        metadata.LastPredictionBefore = before;
        metadata.LastAccuracyBefore = accuracyBefore;
        _store.Save(_preprocessor, _baselineModel, updatedModel, _trainingData.Schema,
            metadata, updatedFeedback);

        // The active model changes only once the complete checkpoint has been saved.
        _model = updatedModel;
        _currentParameters = updatedParameters;
        _feedback.Add(newRecord);
        LastRetraining = result;
        return result;
    }

    // Compare the baseline and updated model parameters, returning a summary of the changes.
    private static RetrainingResult CompareParameters(LinearBinaryModelParameters baseline,
        LinearBinaryModelParameters updated, int feedbackCount, double accuracyBefore,
        double accuracyAfter, SentimentPrediction before, SentimentPrediction after)
    {
        var originalWeights = baseline.Weights;
        var updatedWeights = updated.Weights;
        if (originalWeights.Count != updatedWeights.Count)
            throw new InvalidOperationException("The model feature dimensions do not match.");

        const float tolerance = 0.000001f;
        var changes = Enumerable.Range(0, originalWeights.Count)
            .Select(i => new WeightChange(i, originalWeights[i], updatedWeights[i]))
            .Where(x => Math.Abs(x.Difference) > tolerance)
            .OrderByDescending(x => Math.Abs(x.Difference)).ToArray();

        return new RetrainingResult
        {
            FeedbackCount = feedbackCount,
            TotalWeights = originalWeights.Count,
            ChangedWeights = changes.Length,
            OriginalBias = baseline.Bias,
            UpdatedBias = updated.Bias,
            AccuracyBefore = accuracyBefore,
            AccuracyAfter = accuracyAfter,
            PredictionBefore = before,
            PredictionAfter = after,
            TopChanges = changes.Take(20).ToArray()
        };
    }
}
