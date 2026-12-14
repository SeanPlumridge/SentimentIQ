
using Microsoft.ML.Data;

namespace SentimentIQ.Models;

// Input schema adapted from the Microsoft ML.NET sentiment tutorial.
public class SentimentData
{
    [LoadColumn(0)]
    public string SentimentText { get; set; } = string.Empty; // The text of the sentiment sample.

    [LoadColumn(1)]
    [ColumnName("Label")]
    public bool Sentiment { get; set; } // The sentiment label (true for positive, false for negative).
}
