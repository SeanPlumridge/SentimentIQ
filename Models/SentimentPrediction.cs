
using Microsoft.ML.Data;

namespace SentimentIQ.Models;

// Output schema adapted from the Microsoft ML.NET sentiment tutorial.
public class SentimentPrediction
{
    [ColumnName("PredictedLabel")]
    public bool Prediction { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }

    public string SentimentLabel =>
        Prediction ? "Positive" : "Negative";

    public float Confidence =>
        Prediction ? Probability : 1f - Probability;
}
