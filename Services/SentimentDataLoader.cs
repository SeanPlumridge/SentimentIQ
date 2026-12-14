
using Microsoft.ML;
using SentimentIQ.Models;

namespace SentimentIQ.Services;

public static class SentimentDataLoader
{
    // Loads the cleaned sentiment dataset into ML.NET.
    public static IDataView LoadData(MLContext mlContext)
    {
        string dataPath = Path.Combine(
            AppContext.BaseDirectory,
            "Data",
            "sentiment-data.tsv");

        if (!File.Exists(dataPath))
        {
            throw new FileNotFoundException(
                "The sentiment dataset could not be found.",
                dataPath); 
        }

        return mlContext.Data.LoadFromTextFile<SentimentData>(
            path: dataPath,
            hasHeader: true,
            separatorChar: '\t');
    }
}
