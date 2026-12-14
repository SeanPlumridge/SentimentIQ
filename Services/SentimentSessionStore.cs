using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text.Json;
using Microsoft.ML;
using SentimentIQ.Models;

namespace SentimentIQ.Services;

// All session files are saved together so feedback and model versions cannot drift apart.
// ML.NET model persistence adapted from Microsoft Learn:
// https://learn.microsoft.com/en-us/dotnet/machine-learning/how-to-guides/save-load-machine-learning-models-ml-net
internal sealed class SentimentSessionStore
{
    private readonly MLContext _mlContext;

    public string SessionPath { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "SentimentIQ", "session.zip");

    public SentimentSessionStore(MLContext mlContext)
    {
        _mlContext = mlContext;
    }

    public bool Exists => File.Exists(SessionPath);

    public void Save(ITransformer preprocessor, ITransformer baselineModel,
        ITransformer currentModel, DataViewSchema inputSchema,
        SessionMetadata metadata, List<SentimentData> feedback)
    {
        string directory = Path.GetDirectoryName(SessionPath)!;
        Directory.CreateDirectory(directory);
        string temporaryPath = Path.Combine(directory, $"{Guid.NewGuid():N}.tmp");

        try
        {
            using (var file = File.Create(temporaryPath))
            {
                using (var archive = new ZipArchive(file, ZipArchiveMode.Create, leaveOpen: true))
                {
                    WriteModel(archive, "preprocessor.zip", preprocessor, inputSchema);
                    WriteModel(archive, "baseline-model.zip", baselineModel, inputSchema);
                    WriteModel(archive, "current-model.zip", currentModel, inputSchema);
                    WriteJson(archive, "feedback.json", feedback);
                    WriteJson(archive, "session.json", metadata);
                }
                file.Flush(flushToDisk: true);
            }

            // Replace the previous checkpoint only after the entire new archive is written.
            if (File.Exists(SessionPath))
                File.Replace(temporaryPath, SessionPath, null);
            else
                File.Move(temporaryPath, SessionPath);
        }
        finally
        {
            // A failed save must not replace the last committed session.
            if (File.Exists(temporaryPath))
            {
                try { File.Delete(temporaryPath); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }
    }

    public SavedSession Load(string expectedDataset, string expectedTraining, string expectedTesting)
    {
        // Only load the checkpoint written locally by this application.
        using var archive = ZipFile.OpenRead(SessionPath);
        var metadata = ReadJson<SessionMetadata>(archive, "session.json");

        if (metadata.Version != 1 || metadata.DatasetFingerprint != expectedDataset ||
            metadata.TrainingFingerprint != expectedTraining ||
            metadata.TestingFingerprint != expectedTesting)
        {
            throw new InvalidDataException(
                "The saved session does not match the current dataset or training configuration.");
        }

        var feedback = ReadJson<List<SentimentData>>(archive, "feedback.json");
        return new SavedSession(
            ReadModel(archive, "preprocessor.zip"),
            ReadModel(archive, "baseline-model.zip"),
            ReadModel(archive, "current-model.zip"), metadata, feedback);
    }

    private void WriteModel(ZipArchive archive, string name,
        ITransformer model, DataViewSchema schema)
    {
        // ML.NET needs a seekable stream. A ZIP entry stream is not seekable.
        using var buffer = new MemoryStream();
        _mlContext.Model.Save(model, schema, buffer);
        using var entry = archive.CreateEntry(name, CompressionLevel.NoCompression).Open();
        entry.Write(buffer.ToArray());
    }

    private ITransformer ReadModel(ZipArchive archive, string name)
    {
        using var entry = GetEntry(archive, name).Open();
        using var buffer = new MemoryStream();
        entry.CopyTo(buffer);
        buffer.Position = 0;
        return _mlContext.Model.Load(buffer, out _);
    }

    private static void WriteJson<T>(ZipArchive archive, string name, T value)
    {
        using var entry = archive.CreateEntry(name, CompressionLevel.Optimal).Open();
        JsonSerializer.Serialize(entry, value, new JsonSerializerOptions { WriteIndented = true });
    }

    private static T ReadJson<T>(ZipArchive archive, string name) where T : class
    {
        using var entry = GetEntry(archive, name).Open();
        return JsonSerializer.Deserialize<T>(entry)
            ?? throw new InvalidDataException($"Missing or invalid {name}.");
    }

    private static ZipArchiveEntry GetEntry(ZipArchive archive, string name) =>
        archive.GetEntry(name) ?? throw new InvalidDataException($"Missing session file: {name}.");
}

// Stores the information needed to display the last retraining operation after a restart.
// The actual current accuracy, weights, bias and after-prediction are recomputed on load.
internal sealed class SessionMetadata
{
    public SessionMetadata() { }
    public int Version { get; set; } = 1;
    public string DatasetFingerprint { get; set; } = "";
    public string TrainingFingerprint { get; set; } = "";
    public string TestingFingerprint { get; set; } = "";
    public double? LastAccuracyBefore { get; set; }
    public SentimentPrediction? LastPredictionBefore { get; set; }
}

internal sealed record SavedSession(
    ITransformer Preprocessor,
    ITransformer BaselineModel,
    ITransformer CurrentModel,
    SessionMetadata Metadata,
    List<SentimentData> Feedback);
