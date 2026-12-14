
using Microsoft.ML.Data;
using SentimentIQ.Models;

namespace SentimentIQ.Services;

// Defines the machine learning operations available to the UI.
public interface ISentimentService
{
    int TrainingCount { get; }
    int TestingCount { get; }
    int WeightCount { get; }

    float Bias { get; }
    float BaselineBias { get; }

    bool IsTrained { get; }
    bool RestoredSession { get; }

    string? LastFeedbackComment { get; }
    bool LastFeedbackSentiment { get; }

    RetrainingResult? LastRetraining { get; }

    CalibratedBinaryClassificationMetrics Initialize();

    CalibratedBinaryClassificationMetrics ResetLearning();

    SentimentPrediction Predict(string comment);

    RetrainingResult Retrain(
        string comment,
        bool correctSentiment);
}
