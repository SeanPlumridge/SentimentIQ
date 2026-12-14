
namespace SentimentIQ.Models;

// Represents the change to an individual model weight.
public sealed record WeightChange(
    int Index,
    float Original,
    float Updated)
{
    public float Difference => Updated - Original;
}

// Contains the results of a retraining operation.
public sealed class RetrainingResult
{
    public int FeedbackCount { get; init; } // Number of feedback samples used for retraining.

    public int TotalWeights { get; init; } //  Total number of weights in the model.

    public int ChangedWeights { get; init; } // Number of weights that changed during retraining.

    public float OriginalBias { get; init; } // The bias value of the model before retraining.

    public float UpdatedBias { get; init; } // The bias value of the model after retraining.

    public float BiasDifference =>
        UpdatedBias - OriginalBias; // The change in bias value due to retraining.

    public double AccuracyBefore { get; init; } // The accuracy of the model before retraining.

    public double AccuracyAfter { get; init; } // The accuracy of the model after retraining.

    public SentimentPrediction PredictionBefore { get; init; }
        = new(); // The prediction made by the model before retraining.

    public SentimentPrediction PredictionAfter { get; init; }
        = new(); // The prediction made by the model after retraining.

    public IReadOnlyList<WeightChange> TopChanges { get; init; }
        = Array.Empty<WeightChange>(); // The top weight changes resulting from retraining.

    public bool ParametersChanged =>
        ChangedWeights > 0 ||
        Math.Abs(BiasDifference) > 0.000001f; // Indicates whether any model parameters (weights or bias) changed during retraining.
}
