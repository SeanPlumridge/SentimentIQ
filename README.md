# SentimentIQ

**An interactive machine learning workstation for sentiment classification and human-guided model refinement.**

C# · .NET 10 · ML.NET · Windows Forms · Natural language processing

SentimentIQ is a desktop application that classifies English-language reviews as positive or negative, accepts labelled feedback, and continues training a local machine learning model. Rather than treating the classifier as a black box, it exposes the changes to its learned coefficients, bias, and evaluation metrics after each retraining operation.

The project was developed by Sean Plumridge as part of NSCC's Advanced Topics in Programming course (PROG 2200). It explores the full supervised learning workflow: data preparation, training, evaluation, inference, feedback, and model persistence.

## Application in action

![SentimentIQ dashboard showing a positive review prediction and baseline model metrics](docs/screenshots/sentiment-analysis.png)

*December 14, 2026 demonstration — a fresh baseline with a positive prediction at 75.59% estimated confidence. Metrics are measured application output, not hardcoded values.*

## Key capabilities

- **Sentiment inference:** classify a comment and display the estimated confidence in the predicted class.
- **Human-guided retraining:** incorporate user-labelled comments into the original training data and continue learning from the current model parameters.
- **Parameter transparency:** compare learned weights and bias against the original baseline; inspect the 20 largest absolute weight changes.
- **Model evaluation:** measure performance on a separate test partition, reporting baseline and current accuracy alongside baseline ROC AUC and F1.
- **Persistent learning:** save and restore the model, feedback, and session metadata locally, with an option to reset to the original baseline.
- **Responsive desktop UI:** run computationally intensive training outside the UI thread and prevent conflicting interactions while training is active.

## Observed model performance

The December 14 demonstration displayed the following baseline results:

| Metric | Observed result |
| --- | ---: |
| Training records | 2,383 |
| Held-out test records | 598 |
| Test accuracy | **78.43%** |
| ROC AUC | **0.8665** |
| F1 score | 0.7929 |
| Learned coefficients | 30,727 |
| Bias | -0.119296 |

These values describe the captured run. Earlier development builds produced different dataset counts and metrics; a fresh baseline depends on the dataset and training configuration used. The screenshot documents the displayed results, rather than an independently reproduced benchmark of every repository revision.

Following the December 14 demonstration, two malformed review records were corrected. The current dataset contains 2,979 valid, unique labelled reviews, comprising 1,488 positive and 1,491 negative examples. The performance metrics above describe the earlier demonstration and may differ when training against the corrected dataset.

## Machine learning workflow

SentimentIQ uses **supervised binary classification with L-BFGS logistic regression**. Logistic regression is appropriate for the positive/negative target, and this ML.NET trainer supports continued training from existing parameters.

```mermaid
flowchart TD
    A[Labelled review dataset] --> B[Training and test split]
    B --> C[Fit text preprocessor on training data]
    C --> D[Transform training examples into features]
    D --> E[Train logistic regression predictor]
    E --> F[Combine preprocessor and predictor]
    F --> G[Evaluate on held-out data]
    F --> H[Predict sentiment]
    H --> I[User supplies labelled feedback]
    I --> J[Combine original training data and feedback]
    J --> K[Reuse fitted preprocessor]
    K --> L[Continue training from current parameters]
    L --> M[Evaluate and compare against baseline]
    M --> N[Save and activate updated model]
    N --> H
```

Text is converted into numerical features using `FeaturizeText()`. The preprocessor is fitted on the training partition, then reused for prediction and retraining. The baseline and updated predictors are evaluated on the same held-out test partition; exact test records are excluded from feedback training.

### Continued training, not just a new prediction

The core of the retraining implementation is in `Services/SentimentService.cs`:

```csharp
var predictor = CreateTrainer().Fit(
    _preprocessor.Transform(combinedData),
    _currentParameters);
```

The combined data contains the original training examples and accumulated labelled feedback. The fitted preprocessor keeps the feature mapping stable, while the current parameters supply the warm-start values for the trainer. The newly fitted predictor is appended to the existing preprocessor, and its coefficients are compared against the preserved baseline.

For each weight, the inspector calculates `updated - original`. Changes exceeding an absolute tolerance of `0.000001` are counted; the 20 largest absolute changes and the bias difference are displayed. A larger coefficient change does not necessarily imply better predictive performance.

![Earlier SentimentIQ development dashboard showing completed retraining and a populated weight comparison table](docs/screenshots/retraining-inspector.png)

*December 7, 2026 development capture — the earlier session-mode build demonstrating feedback, before/after confidence, and actual parameter differences. The baseline metrics differ from the December 14 capture above.*

### Demonstrated feedback correction

In a separate December 7 development test, the fifth comment in a sequential feedback exercise was:

> I honestly couldn't find anything to complain about.

| Stage | Predicted sentiment | Estimated confidence |
| --- | --- | ---: |
| Before retraining on the labelled example | Negative | 63.32% |
| After retraining with the user's positive label | Positive | 51.82% |

The estimated probability of positive sentiment increased from 36.68% to 51.82%, crossing the decision boundary. This illustrates the effect of user feedback on the model's prediction; it is not evidence of improved generalization to unseen reviews. Test accuracy must be assessed separately.

## Dataset and evaluation design

The training data comes from the [UCI Sentiment Labelled Sentences dataset](https://doi.org/10.24432/C57604), originally containing 3,000 labelled Amazon, IMDb and Yelp reviews. Original source files and attribution are retained in `Data/`.

The derived `Data/sentiment-data.tsv` combines the source files, validates binary labels, trims text, and removes duplicate or conflicting records during preparation. A reproducible approximately 80/20 split uses seed 42. The application displays the actual record counts and model metrics for the loaded dataset.

- The input is `SentimentText`; the supervised target is `Label` (`1` / `true` for positive and `0` / `false` for negative).
- The held-out data is used for evaluation, not training.
- Accuracy measures correct predictions; ROC AUC measures class separation across thresholds; F1 balances positive precision and recall.
- L1 regularization was set to 0 and L2 to 1 in the documented baseline implementation.

## Software architecture

```mermaid
flowchart LR
    P[Program.cs] --> F[Form1]
    F --> I[ISentimentService]
    S[SentimentService] -. implements .-> I
    S --> D[SentimentDataLoader]
    S --> T[SentimentSessionStore]
    D --> V[TSV dataset]
    T --> Z[Local session archive]
```

| Component | Responsibility |
| --- | --- |
| `Program.cs` | Application entry point and manual constructor dependency injection. |
| `Form1.cs` | Dashboard, event handlers, input validation, and asynchronous UI orchestration. |
| `Models/` | Input schema, prediction output, and retraining comparison results. |
| `Services/ISentimentService.cs` | Contract consumed by the user interface. |
| `Services/SentimentService.cs` | Training, evaluation, inference, and continued training. |
| `Services/SentimentDataLoader.cs` | Loads the cleaned dataset into an ML.NET `IDataView`. |
| `Services/SentimentSessionStore.cs` | Persists and restores model and feedback state. |

The form receives its machine learning service through constructor injection instead of constructing it directly. Expensive training runs through `Task.Run` and is awaited by the interface. The service owns the learning state; the UI presents results rather than implementing the training algorithm itself.

### Local persistence

The saved session is stored at `%LOCALAPPDATA%\SentimentIQ\session.zip`. It groups the fitted preprocessor, original baseline, current model, feedback, and session metadata into one archive. The implementation writes a temporary archive before replacing the prior session and checks dataset/partition fingerprints when restoring compatible learning.

No external AI service, API key, or database is needed. Saved feedback remains on the local computer. Run one instance at a time and avoid entering sensitive information.

## Getting started

**Requirements:** Windows, .NET 10 SDK, and NuGet access to restore `Microsoft.ML` 6.0.0. Visual Studio 2026 with the .NET desktop development workload is recommended.

From the repository root:

```powershell
dotnet restore .\SentimentIQ.csproj
dotnet build .\SentimentIQ.csproj -c Release
dotnet run --project .\SentimentIQ.csproj -c Release
```

Alternatively, open `SentimentIQ.slnx` in Visual Studio and press F5. The project copies the required TSV to the build output. A first launch trains a baseline automatically; subsequent launches restore a compatible saved session.

**Try it:** enter a new review, select **Analyze sentiment**, choose the intended positive or negative label, and select **Retrain model**. Inspect the before/after prediction, changed weights, bias, and current test accuracy. **Reset learning** discards accumulated feedback after confirmation and restores the original baseline. Exact duplicate dataset comments or feedback are rejected for retraining.

## Limitations and design trade-offs

SentimentIQ is a binary English-language review classifier, not a general-purpose language model. Sarcasm, negation, ambiguous or neutral text, and unfamiliar language can be misclassified. The fixed preprocessing pipeline preserves feature positions for meaningful coefficient comparison, but entirely new vocabulary may not receive dedicated features. Confidence is an estimate, not a guarantee of correctness. Continued training may improve a specific example while reducing accuracy on unseen data.

## Sources and attribution

### Dataset and associated research

- Kotzias, D. (2015). *Sentiment Labelled Sentences* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C57604>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original files are retained; the derived TSV combines, validates, trims, and deduplicates the source records.
- Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). From Group to Individual Labels Using Deep Features. *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 597–606. <https://doi.org/10.1145/2783258.2783380>.

### Course materials

David Russell, NSCC PROG 2200 — Advanced Topics in Programming:

- *Sample ITransformer BuildAndTrainModel() Method* — text featurization and classification pipeline.
- *Sample ML Code* — continued training and weight comparison.
- *ML Process* — training, evaluation, persistence, and retraining sequence.
- *Machine Learning Terminology* and *ML Support Links* — terminology and supporting references.
- *C# Code Dep Inject*, *Dependency Injection Resource*, and *Dependency Injection Resource #2* — interfaces, separation of concerns, and constructor injection.

### Microsoft Learn

- [ML.NET sentiment analysis tutorial](https://learn.microsoft.com/en-us/dotnet/machine-learning/tutorials/sentiment-analysis)
- [Train and evaluate a model](https://learn.microsoft.com/en-us/dotnet/machine-learning/how-to-guides/train-machine-learning-model-ml-net)
- [Retrain a model](https://learn.microsoft.com/en-us/dotnet/machine-learning/how-to-guides/retrain-model-ml-net)
- [Save and load trained models](https://learn.microsoft.com/en-us/dotnet/machine-learning/how-to-guides/save-load-machine-learning-models-ml-net)

### AI-assisted development

OpenAI ChatGPT was used as a development assistant for assignment planning, explanation of ML.NET concepts, code generation and refinement, interface styling, debugging, documentation and review. Generated suggestions were integrated, tested and validated in the local Visual Studio environment during development. This attribution is provided transparently; use of AI assistance remains subject to NSCC and course-specific academic integrity requirements.

---

**Sean Plumridge** · [seanplumridge.com](https://seanplumridge.com/)
