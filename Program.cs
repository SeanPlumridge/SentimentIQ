
using SentimentIQ.Services;

namespace SentimentIQ;

internal static class Program
{
    [STAThread]
    static void Main()
    {
        ApplicationConfiguration.Initialize();

        // Create the application's machine learning service.
        ISentimentService sentimentService =
            new SentimentService();

        // Inject the dependency into the main form.
        Application.Run(new Form1(sentimentService));
    }
}
