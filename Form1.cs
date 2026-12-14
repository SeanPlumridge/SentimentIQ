using System;
using System.Drawing;
using System.Threading.Tasks;
using System.Windows.Forms;
using SentimentIQ.Models;
using SentimentIQ.Services;

namespace SentimentIQ;

public partial class Form1 : Form
{
    // Machine learning service with persistent session support.
    private readonly ISentimentService _sentimentService;

    // Slate-blue visual palette: brighter surfaces and readable control states.
    private static readonly Color Canvas = Color.FromArgb(27, 44, 67);
    private static readonly Color Surface = Color.FromArgb(48, 71, 97);
    private static readonly Color InputSurface = Color.FromArgb(35, 55, 79);
    private static readonly Color Border = Color.FromArgb(82, 105, 130);
    private static readonly Color PrimaryText = Color.FromArgb(245, 248, 253);
    private static readonly Color MutedText = Color.FromArgb(205, 217, 232);
    private static readonly Color Accent = Color.FromArgb(40, 102, 210);
    private static readonly Color AccentHover = Color.FromArgb(43, 106, 205);
    private static readonly Color AccentText = Color.FromArgb(185, 215, 255);
    private static readonly Color PositiveColor = Color.FromArgb(110, 231, 183);
    private static readonly Color NegativeColor = Color.FromArgb(255, 176, 187);
    private static readonly Color WarningColor = Color.FromArgb(252, 213, 142);
    private static readonly Color DisabledSurface = Color.FromArgb(69, 92, 118);
    private static readonly Color DisabledText = Color.FromArgb(214, 226, 239);
    private static readonly Color TableHeader = Color.FromArgb(64, 90, 118);
    private static readonly Color TableAlternate = Color.FromArgb(41, 62, 87);
    private static readonly Color TableSelection = Color.FromArgb(54, 93, 144);

    // Interface controls.
    private readonly TextBox _txtComment = new();
    private readonly Button _btnPredict = new DashboardButton();
    private readonly Button _btnRetrain = new DashboardButton();
    private readonly Button _btnReset = new DashboardButton();
    private readonly RadioButton _rbPositive = new DashboardRadio();
    private readonly RadioButton _rbNegative = new DashboardRadio();
    private readonly DataGridView _gridWeights = new();

    private readonly Label _lblHeaderStatus = new();
    private readonly Label _lblBaseline = new();
    private readonly Label _lblBaselineDetail = new();
    private readonly Label _lblCurrent = new();
    private readonly Label _lblCurrentDetail = new();
    private readonly Label _lblAuc = new();
    private readonly Label _lblQualityDetail = new();
    private readonly Label _lblWeights = new();
    private readonly Label _lblPrediction = new();
    private readonly Label _lblOutcome = new();
    private readonly Label _lblBefore = new();
    private readonly Label _lblAfter = new();
    private readonly Label _lblComparison = new();
    private readonly Label _lblBias = new();
    private readonly Label _lblInspectorDetail = new();
    private readonly Label _lblStatus = new();

    private bool _ready;
    private bool _busy;
    private double _baselineAccuracy;

    // -------------------- Form initialization and layout --------------------
    public Form1(ISentimentService sentimentService)
    {
        _sentimentService = sentimentService
            ?? throw new ArgumentNullException(
                nameof(sentimentService));

        InitializeComponent();

        BuildInterface();
        RegisterEvents();
        UpdateControls();
    }


    // -------------------- Layout and styling --------------------

    private void BuildInterface()
    {
        SuspendLayout();

        Text = "SentimentIQ | Machine Learning Workstation";
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(1120, 780);
        MinimumSize = new Size(960, 710);
        BackColor = Canvas;
        ForeColor = PrimaryText;
        Font = new Font("Segoe UI", 10f);

        var root = CreateTable(1, 5, Canvas);
        root.Padding = new Padding(18);
        root.AutoScroll = false;
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 65));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 104));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 304));
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 29));

        root.Controls.Add(BuildHeader(), 0, 0);
        root.Controls.Add(BuildMetrics(), 0, 1);
        root.Controls.Add(BuildWorkspace(), 0, 2);
        root.Controls.Add(BuildInspector(), 0, 3);
        root.Controls.Add(BuildStatusBar(), 0, 4);

        Controls.Add(root);
        ResumeLayout(true);
    }

    // Build the header section with application title, status, and reset button.
    private Control BuildHeader()
    {
        var header = CreateTable(4, 1, Canvas);
        header.Margin = new Padding(0, 0, 0, 10);
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 58));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 155));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 170));
        header.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var mark = MakeLabel("IQ", 19, FontStyle.Bold, Color.White,
            ContentAlignment.MiddleCenter);
        mark.BackColor = Accent;
        mark.Margin = new Padding(0, 2, 10, 5);
        header.Controls.Add(mark, 0, 0);

        var heading = CreateTable(1, 2, Canvas);
        heading.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        heading.RowStyles.Add(new RowStyle(SizeType.Absolute, 32));
        heading.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        heading.Controls.Add(MakeLabel("SentimentIQ", 21,
            FontStyle.Bold, PrimaryText), 0, 0);
        heading.Controls.Add(MakeLabel("MACHINE LEARNING WORKSTATION", 8.5f,
            FontStyle.Regular, MutedText), 0, 1);
        header.Controls.Add(heading, 1, 0);

        SetLabel(_lblHeaderStatus, "NOT READY", 9, FontStyle.Bold,
            MutedText, ContentAlignment.MiddleRight);
        StyleButton(_btnReset, "Reset learning");
        _btnReset.Margin = new Padding(8, 10, 8, 10);
        _btnReset.AccessibleDescription = "Discard saved feedback and restore the original baseline model";
        header.Controls.Add(_btnReset, 2, 0);
        header.Controls.Add(_lblHeaderStatus, 3, 0);
        return header;
    }

    // Build the metrics section with baseline and current accuracy, AUC, and model weights.
    private Control BuildMetrics()
    {
        var metrics = CreateTable(4, 1, Canvas);
        metrics.Margin = new Padding(0, 0, 0, 10);
        for (int i = 0; i < 4; i++)
            metrics.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25));
        metrics.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        metrics.Controls.Add(MetricCard("BASELINE ACCURACY", _lblBaseline,
            _lblBaselineDetail, "--", "Original held-out test set", 0), 0, 0);
        metrics.Controls.Add(MetricCard("CURRENT ACCURACY", _lblCurrent,
            _lblCurrentDetail, "--", "Compared with baseline", 1), 1, 0);
        metrics.Controls.Add(MetricCard("BASELINE AUC", _lblAuc,
            _lblQualityDetail, "--", "F1 score: --", 2), 2, 0);
        metrics.Controls.Add(MetricCard("MODEL WEIGHTS", _lblWeights,
            MakeLabel("", 9, FontStyle.Regular, MutedText), "--",
            "L-BFGS logistic regression", 3), 3, 0);
        return metrics;
    }

    // Build a single metric card with title, value, and detail labels.
    private Control MetricCard(string title, Label value, Label detail,
        string initialValue, string initialDetail, int index)
    {
        var card = CreateCard();
        card.AccentTop = true;
        card.Padding = new Padding(14, 10, 14, 8);
        card.Margin = new Padding(index == 0 ? 0 : 5, 0,
            index == 3 ? 0 : 5, 0);

        var content = CreateTable(1, 3, Surface);
        content.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 18));
        content.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 20));

        content.Controls.Add(MakeLabel(title, 9f,
            FontStyle.Bold, MutedText), 0, 0);
        SetLabel(value, initialValue, 22, FontStyle.Bold, PrimaryText);
        SetLabel(detail, initialDetail, 9f, FontStyle.Regular, MutedText);
        content.Controls.Add(value, 0, 1);
        content.Controls.Add(detail, 0, 2);
        card.Controls.Add(content);
        return card;
    }

    // Build the main workspace with sentiment analysis and retraining sections.
    private Control BuildWorkspace()
    {
        var workspace = CreateTable(2, 1, Canvas);
        workspace.Margin = new Padding(0, 0, 0, 10);
        workspace.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 53));
        workspace.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 47));
        workspace.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        workspace.Controls.Add(BuildAnalysisCard(), 0, 0);
        workspace.Controls.Add(BuildLearningCard(), 1, 0);
        return workspace;
    }

    // Build the sentiment analysis card with input textbox, prediction button, and feedback options.
    private Control BuildAnalysisCard()
    {
        var card = CreateCard();
        card.Margin = new Padding(0, 0, 5, 0);
        var content = CreateTable(1, 6, Surface);
        content.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 26));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 23));
        content.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 44));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 23));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));

        content.Controls.Add(MakeLabel("01 / SENTIMENT ANALYSIS", 11,
            FontStyle.Bold, AccentText), 0, 0);
        content.Controls.Add(MakeLabel("Enter or paste a comment or review below", 9.5f,
            FontStyle.Regular, MutedText), 0, 1);

        _txtComment.Dock = DockStyle.Fill;
        _txtComment.Multiline = true;
        _txtComment.ScrollBars = ScrollBars.Vertical;
        _txtComment.MaxLength = 2000;
        _txtComment.AccessibleName = "Comment to analyze";
        _txtComment.BackColor = InputSurface;
        _txtComment.ForeColor = PrimaryText;
        _txtComment.Font = new Font("Segoe UI", 11f);
        _txtComment.BorderStyle = BorderStyle.FixedSingle;
        _txtComment.Margin = new Padding(0, 3, 0, 4);
        content.Controls.Add(_txtComment, 0, 2);

        var prediction = CreateTable(2, 1, Surface);
        prediction.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 165));
        prediction.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        prediction.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        StyleButton(_btnPredict, "Analyze sentiment");
        _btnPredict.Margin = new Padding(0, 5, 8, 5);
        SetLabel(_lblPrediction, "No prediction yet", 11,
            FontStyle.Bold, MutedText);
        _lblPrediction.AccessibleName = "Predicted sentiment and confidence";
        _lblPrediction.Margin = new Padding(5, 0, 0, 0);
        prediction.Controls.Add(_btnPredict, 0, 0);
        prediction.Controls.Add(_lblPrediction, 1, 0);
        content.Controls.Add(prediction, 0, 3);

        content.Controls.Add(MakeLabel("02 / PROVIDE TRAINING FEEDBACK", 10,
            FontStyle.Bold, AccentText), 0, 4);

        var feedback = CreateTable(3, 1, Surface);
        feedback.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25));
        feedback.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25));
        feedback.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        feedback.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        StyleRadio(_rbPositive, "Positive", PositiveColor);
        StyleRadio(_rbNegative, "Negative", NegativeColor);
        StyleButton(_btnRetrain, "Retrain model");
        _btnRetrain.Margin = new Padding(6, 4, 0, 4);
        feedback.Controls.Add(_rbPositive, 0, 0);
        feedback.Controls.Add(_rbNegative, 1, 0);
        feedback.Controls.Add(_btnRetrain, 2, 0);
        content.Controls.Add(feedback, 0, 5);
        card.Controls.Add(content);
        return card;
    }

    // Build the learning card with retraining results, before/after predictions, and feedback summary.
    private Control BuildLearningCard()
    {
        var card = CreateCard();
        card.Margin = new Padding(5, 0, 0, 0);
        var content = CreateTable(1, 5, Surface);
        content.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 26));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 31));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 66));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 62));
        content.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        content.Controls.Add(MakeLabel("03 / LAST RETRAINING RESULTS", 11,
            FontStyle.Bold, AccentText), 0, 0);
        SetLabel(_lblOutcome, "Awaiting user feedback", 13,
            FontStyle.Bold, PrimaryText);
        content.Controls.Add(_lblOutcome, 0, 1);

        var beforeAfter = CreateTable(2, 1, Surface);
        beforeAfter.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        beforeAfter.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        beforeAfter.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        beforeAfter.Controls.Add(PredictionCard("BEFORE / CONFIDENCE", _lblBefore,
            new Padding(0, 2, 4, 4)), 0, 0);
        beforeAfter.Controls.Add(PredictionCard("AFTER / CONFIDENCE", _lblAfter,
            new Padding(4, 2, 0, 4)), 1, 0);
        content.Controls.Add(beforeAfter, 0, 2);

        SetLabel(_lblComparison,
            "Feedback records: 0\nWeights changed: --\nLast accuracy change: --",
            10, FontStyle.Regular, PrimaryText, ContentAlignment.MiddleLeft, false);
        content.Controls.Add(_lblComparison, 0, 3);

        SetLabel(_lblBias, "Baseline bias: --\nCurrent bias: --", 9.5f,
            FontStyle.Regular, MutedText, ContentAlignment.MiddleLeft, false);
        content.Controls.Add(_lblBias, 0, 4);
        card.Controls.Add(content);
        return card;
    }

    //
    private Control PredictionCard(string caption, Label value, Padding margin)
    {
        var panel = CreateTable(1, 2, InputSurface);
        panel.Padding = new Padding(10, 6, 10, 6);
        panel.Margin = margin;
        panel.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        panel.RowStyles.Add(new RowStyle(SizeType.Absolute, 17));
        panel.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        panel.Controls.Add(MakeLabel(caption, 8, FontStyle.Bold, MutedText), 0, 0);
        SetLabel(value, "--", 12, FontStyle.Bold, PrimaryText);
        panel.Controls.Add(value, 0, 1);
        return panel;
    }

    // Build the model parameter inspector with a grid of weight changes and retraining summary.
    private Control BuildInspector()
    {
        var card = CreateCard();
        card.Padding = new Padding(14, 9, 14, 10);
        var content = CreateTable(1, 2, Surface);
        content.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        content.RowStyles.Add(new RowStyle(SizeType.Absolute, 38));
        content.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

        var heading = CreateTable(2, 1, Surface);
        heading.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 48));
        heading.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 52));
        heading.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        heading.Controls.Add(MakeLabel("04 / MODEL PARAMETER INSPECTOR", 11,
            FontStyle.Bold, AccentText), 0, 0);
        SetLabel(_lblInspectorDetail, "Awaiting first retraining operation", 9,
            FontStyle.Regular, MutedText, ContentAlignment.MiddleRight);
        heading.Controls.Add(_lblInspectorDetail, 1, 0);
        content.Controls.Add(heading, 0, 0);

        ConfigureWeightGrid();
        content.Controls.Add(_gridWeights, 0, 1);
        card.Controls.Add(content);
        return card;
    }

    // Build the status bar with current operation and ML.NET / persistent session info.
    private Control BuildStatusBar()
    {
        var status = CreateTable(2, 1, Canvas);
        status.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        status.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 175));
        status.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        SetLabel(_lblStatus, "Preparing model...", 9.5f,
            FontStyle.Regular, MutedText);
        status.Controls.Add(_lblStatus, 0, 0);
        status.Controls.Add(MakeLabel("ML.NET  /  PERSISTENT", 9,
            FontStyle.Bold, MutedText, ContentAlignment.MiddleRight), 1, 0);
        return status;
    }

    // -------------------- Control creation and styling helpers --------------------
    private static TableLayoutPanel CreateTable(int columns, int rows, Color color)
    {
        return new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = columns,
            RowCount = rows,
            GrowStyle = TableLayoutPanelGrowStyle.FixedSize,
            BackColor = color,
            Margin = System.Windows.Forms.Padding.Empty,
            Padding = System.Windows.Forms.Padding.Empty
        };
    }

    // Build a dashboard card with accent top border and padding.
    private static DashboardCard CreateCard()
    {
        return new DashboardCard
        {
            Dock = DockStyle.Fill,
            BackColor = Surface,
            Padding = new Padding(14),
            Margin = System.Windows.Forms.Padding.Empty
        };
    }

    // Build a dashboard button with accent color, hover effects, and bold text.
    private static Label MakeLabel(string text, float size, FontStyle style,
        Color color, ContentAlignment alignment = ContentAlignment.MiddleLeft)
    {
        var label = new Label();
        SetLabel(label, text, size, style, color, alignment);
        return label;
    }

    // Build a dashboard button with accent color, hover effects, and bold text.
    private static void SetLabel(Label label, string text, float size,
        FontStyle style, Color color,
        ContentAlignment alignment = ContentAlignment.MiddleLeft,
        bool ellipsis = true)
    {
        label.AutoSize = false;
        label.Dock = DockStyle.Fill;
        label.Margin = System.Windows.Forms.Padding.Empty;
        label.Text = text;
        label.Font = new Font("Segoe UI", size, style);
        label.ForeColor = color;
        label.TextAlign = alignment;
        label.AutoEllipsis = ellipsis;
    }

    // Build a dashboard button with accent color, hover effects, and bold text.
    private static void StyleButton(Button button, string text)
    {
        button.Dock = DockStyle.Fill;
        button.Text = text;
        button.Font = new Font("Segoe UI", 10, FontStyle.Bold);
        button.ForeColor = Color.White;
        button.BackColor = Accent;
        button.UseVisualStyleBackColor = false;
        button.FlatStyle = FlatStyle.Flat;
        button.FlatAppearance.BorderSize = 1;
        button.FlatAppearance.BorderColor = Accent;
        button.FlatAppearance.MouseOverBackColor = AccentHover;
        button.FlatAppearance.MouseDownBackColor = Color.FromArgb(30, 76, 170);
        button.Cursor = Cursors.Hand;
    }

    // Build a dashboard radio button with accent color, hover effects, and bold text.
    private static void StyleRadio(RadioButton radio, string text, Color color)
    {
        radio.Dock = DockStyle.Fill;
        radio.Text = text;
        radio.ForeColor = color;
        radio.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
        radio.FlatStyle = FlatStyle.Flat;
        radio.BackColor = Surface;
        radio.UseVisualStyleBackColor = false;
        radio.Margin = System.Windows.Forms.Padding.Empty;
        radio.TextAlign = ContentAlignment.MiddleLeft;
    }

    // Configure the weight grid with alternating row colors, header styling, and custom cell formatting.
    private void ConfigureWeightGrid()
    {
        _gridWeights.Dock = DockStyle.Fill;
        _gridWeights.Margin = System.Windows.Forms.Padding.Empty;
        _gridWeights.BackgroundColor = InputSurface;
        _gridWeights.BorderStyle = BorderStyle.None;
        _gridWeights.GridColor = Border;
        _gridWeights.ReadOnly = true;
        _gridWeights.AllowUserToAddRows = false;
        _gridWeights.AllowUserToDeleteRows = false;
        _gridWeights.AllowUserToResizeRows = false;
        _gridWeights.RowHeadersVisible = false;
        _gridWeights.MultiSelect = false;
        _gridWeights.SelectionMode = DataGridViewSelectionMode.FullRowSelect;
        _gridWeights.AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill;
        _gridWeights.CellBorderStyle = DataGridViewCellBorderStyle.SingleHorizontal;
        _gridWeights.ColumnHeadersBorderStyle = DataGridViewHeaderBorderStyle.None;
        _gridWeights.EnableHeadersVisualStyles = false;
        _gridWeights.ColumnHeadersHeightSizeMode = DataGridViewColumnHeadersHeightSizeMode.DisableResizing;
        _gridWeights.ColumnHeadersHeight = 34;
        _gridWeights.RowTemplate.Height = 29;
        _gridWeights.DefaultCellStyle = new DataGridViewCellStyle
        {
            BackColor = InputSurface,
            ForeColor = PrimaryText,
            SelectionBackColor = TableSelection,
            SelectionForeColor = Color.White,
            Font = new Font("Consolas", 10),
            Padding = new Padding(8, 0, 8, 0)
        };
        _gridWeights.AlternatingRowsDefaultCellStyle.BackColor = TableAlternate;
        _gridWeights.ColumnHeadersDefaultCellStyle = new DataGridViewCellStyle
        {
            BackColor = TableHeader,
            ForeColor = MutedText,
            SelectionBackColor = TableHeader,
            SelectionForeColor = MutedText,
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
            Padding = new Padding(8, 0, 8, 0)
        };

        AddWeightColumn("WeightIndex", "Weight index", typeof(int), 18, "N0");
        AddWeightColumn("Original", "Original weight", typeof(float), 27, "F6");
        AddWeightColumn("Updated", "Retrained weight", typeof(float), 28, "F6");
        AddWeightColumn("Difference", "Difference", typeof(float), 27,
            "+0.000000;-0.000000;0.000000");
        _gridWeights.Paint += (_, e) =>
        {
            if (_gridWeights.Rows.Count != 0) return;
            var area = _gridWeights.ClientRectangle;
            area.Y += _gridWeights.ColumnHeadersHeight;
            area.Height -= _gridWeights.ColumnHeadersHeight;
            if (area.Height <= 0) return;

            TextRenderer.DrawText(e.Graphics,
                "No parameter changes yet. Retrain with a labelled comment to compare weights.",
                Font, area, MutedText,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter |
                TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix);
        };

        // A positive weight change is not necessarily an improvement.
        if (_gridWeights.Columns["Difference"] is DataGridViewColumn differenceColumn)
            differenceColumn.DefaultCellStyle.ForeColor = AccentText;
    }

    // Add a column to the weight grid with specified properties.
    private void AddWeightColumn(string name, string caption, Type valueType,
        float fillWeight, string format)
    {
        var column = new DataGridViewTextBoxColumn
        {
            Name = name,
            HeaderText = caption,
            ValueType = valueType,
            FillWeight = fillWeight,
            SortMode = DataGridViewColumnSortMode.Automatic
        };
        column.DefaultCellStyle.Format = format;
        column.DefaultCellStyle.Alignment = DataGridViewContentAlignment.MiddleRight;
        _gridWeights.Columns.Add(column);
    }

    // -------------------- User interaction --------------------

    private void RegisterEvents()
    {
        Shown += async (_, _) => await InitializeModelAsync();
        _btnPredict.Click += (_, _) => AnalyzeComment();
        _btnRetrain.Click += async (_, _) => await RetrainModelAsync();
        _btnReset.Click += async (_, _) => await ResetLearningAsync();

        _txtComment.TextChanged += (_, _) =>
        {
            _lblPrediction.Text = "No prediction yet";
            _lblPrediction.ForeColor = MutedText;
            _rbPositive.Checked = false;
            _rbNegative.Checked = false;
            // The learning card remains a record of the last retraining.
            UpdateControls();
        };
        _rbPositive.CheckedChanged += (_, _) => UpdateControls();
        _rbNegative.CheckedChanged += (_, _) => UpdateControls();

        FormClosing += (_, e) =>
        {
            if (_busy)
            {
                e.Cancel = true;
                _lblStatus.Text = "Training must finish before the application can close.";
            }
        };
    }

    // Initialize the sentiment analysis model, restoring a saved session or training a baseline if necessary.
    private async Task InitializeModelAsync()
    {
        SetBusy(true);
        SetStatus("Loading saved session or training the first baseline...", WarningColor);
        try
        {
            var metrics = await Task.Run(_sentimentService.Initialize);
            DisplayBaseline(metrics);

            if (_sentimentService.LastRetraining is RetrainingResult result)
            {
                // Show the exact comment associated with the restored comparison.
                _txtComment.Text = _sentimentService.LastFeedbackComment ?? "";
                DisplayRetrainingResults(result, _sentimentService.LastFeedbackSentiment);
                DisplayPrediction(result.PredictionAfter);
            }

            _ready = true;
            SetStatus(_sentimentService.RestoredSession
                ? "Saved learning restored. Continue analyzing or retraining."
                : "Baseline model trained and saved. Enter a comment to begin.", PositiveColor);
        }
        catch (Exception ex)
        {
            _ready = false;
            ShowError(ex);
        }
        finally
        {
            SetBusy(false);
            if (_ready) _txtComment.Focus();
        }
    }

    // Display the baseline metrics in the UI, including accuracy, AUC, and bias information.
    private void DisplayBaseline(Microsoft.ML.Data.CalibratedBinaryClassificationMetrics metrics)
    {
        _baselineAccuracy = metrics.Accuracy;
        _lblBaseline.Text = $"{metrics.Accuracy:P2}";
        _lblBaselineDetail.Text = $"{_sentimentService.TrainingCount:N0} train / " +
            $"{_sentimentService.TestingCount:N0} test";
        _lblCurrent.Text = $"{metrics.Accuracy:P2}";
        _lblCurrentDetail.Text = "Original baseline active";
        _lblCurrentDetail.ForeColor = MutedText;
        _lblAuc.Text = $"{metrics.AreaUnderRocCurve:F4}";
        _lblQualityDetail.Text = $"F1 score: {metrics.F1Score:F4}";
        _lblWeights.Text = $"{_sentimentService.WeightCount:N0}";
        _lblBias.Text = $"Baseline bias: {_sentimentService.BaselineBias:F6}\n" +
            $"Current bias: {_sentimentService.Bias:F6}";
    }

    // Reset the learning process, discarding all saved feedback and restoring the original baseline model.
    private async Task ResetLearningAsync()
    {
        if (_busy) return;
        var choice = MessageBox.Show(this,
            "Reset learning and discard all saved feedback?\n\n" +
            "The original baseline will be restored. If the saved model cannot be loaded, " +
            "a fresh baseline will be trained. This cannot be undone from the application.",
            "Reset learning", MessageBoxButtons.YesNo, MessageBoxIcon.Warning,
            MessageBoxDefaultButton.Button2);
        if (choice != DialogResult.Yes) return;

        SetBusy(true);
        SetStatus("Restoring the original baseline...", WarningColor);
        try
        {
            var metrics = await Task.Run(_sentimentService.ResetLearning);
            DisplayBaseline(metrics);
            ClearRetrainingDisplay();
            _ready = true;
            SetStatus("Learning reset. Original baseline active; feedback cleared.", PositiveColor);
        }
        catch (Exception ex)
        {
            // The service does not activate changes until saving succeeds.
            _ready = _sentimentService.IsTrained;
            ShowError(ex);
        }
        finally
        {
            SetBusy(false);
            if (_ready) _txtComment.Focus();
        }
    }

    // Clear the retraining display, resetting all labels, radio buttons, and the weight grid to their initial state.
    private void ClearRetrainingDisplay()
    {
        _txtComment.Clear();
        _rbPositive.Checked = false;
        _rbNegative.Checked = false;
        _lblPrediction.Text = "No prediction yet";
        _lblPrediction.ForeColor = MutedText;
        _lblOutcome.Text = "Awaiting user feedback";
        _lblOutcome.ForeColor = PrimaryText;
        _lblBefore.Text = "--";
        _lblBefore.ForeColor = PrimaryText;
        _lblAfter.Text = "--";
        _lblAfter.ForeColor = PrimaryText;
        _lblComparison.Text = "Feedback records: 0\nWeights changed: --\nLast accuracy change: --";
        _lblInspectorDetail.Text = "Awaiting first retraining operation";
        _gridWeights.Rows.Clear();
        _gridWeights.Invalidate();
    }

    // Analyze the comment entered by the user, predicting its sentiment and displaying the result in the UI.
    private void AnalyzeComment()
    {
        if (!_ready || _busy) return;
        try
        {
            var prediction = _sentimentService.Predict(_txtComment.Text);
            DisplayPrediction(prediction);
            SetStatus("Analysis complete. Select the correct sentiment to provide feedback.",
                PositiveColor);
        }
        catch (Exception ex)
        {
            ShowError(ex);
        }
    }

    // Retrain the model using the user's labelled feedback, updating the UI with the results and saving the changes.
    private async Task RetrainModelAsync()
    {
        if (!_ready || _busy || (!_rbPositive.Checked && !_rbNegative.Checked))
            return;

        // Capture values on the UI thread before running the training task.
        string comment = _txtComment.Text;
        bool correctSentiment = _rbPositive.Checked;
        SetBusy(true);
        SetStatus("Continuing model training using your labelled feedback...", WarningColor);

        try
        {
            var result = await Task.Run(() =>
                _sentimentService.Retrain(comment, correctSentiment));

            DisplayRetrainingResults(result, correctSentiment);
            DisplayPrediction(result.PredictionAfter);
            _rbPositive.Checked = false;
            _rbNegative.Checked = false;
            SetStatus("Retraining completed. Model and feedback saved.", PositiveColor);
        }
        catch (Exception ex)
        {
            ShowError(ex);
        }
        finally
        {
            SetBusy(false);
        }
    }

    // Display the predicted sentiment and confidence in the UI, updating the label color based on the prediction.
    private void DisplayPrediction(SentimentPrediction prediction)
    {
        _lblPrediction.Text = $"{prediction.SentimentLabel} | {prediction.Confidence:P2} confidence";
        _lblPrediction.ForeColor = prediction.Prediction ? PositiveColor : NegativeColor;
        _lblPrediction.AccessibleDescription = "Estimated confidence in the predicted sentiment";
    }

    // Display the results of the retraining operation, including before/after predictions, accuracy changes, and weight updates.
    private void DisplayRetrainingResults(RetrainingResult result, bool correctSentiment)
    {
        bool correctBefore = result.PredictionBefore.Prediction == correctSentiment;
        bool correctAfter = result.PredictionAfter.Prediction == correctSentiment;

        // Distinguish a changed classification from a correct classification.
        if (!correctBefore && correctAfter)
        {
            _lblOutcome.Text = "Prediction corrected";
            _lblOutcome.ForeColor = PositiveColor;
        }
        else if (correctBefore && correctAfter)
        {
            _lblOutcome.Text = "Prediction agrees with feedback";
            _lblOutcome.ForeColor = PositiveColor;
        }
        else if (correctBefore && !correctAfter)
        {
            _lblOutcome.Text = "Prediction no longer matches label";
            _lblOutcome.ForeColor = WarningColor;
        }
        else
        {
            _lblOutcome.Text = "Prediction still differs from label";
            _lblOutcome.ForeColor = WarningColor;
        }

        _lblBefore.Text = $"{result.PredictionBefore.SentimentLabel} | " +
            $"{result.PredictionBefore.Confidence:P2}";
        _lblBefore.ForeColor = result.PredictionBefore.Prediction ? PositiveColor : NegativeColor;
        _lblAfter.Text = $"{result.PredictionAfter.SentimentLabel} | " +
            $"{result.PredictionAfter.Confidence:P2}";
        _lblAfter.ForeColor = result.PredictionAfter.Prediction ? PositiveColor : NegativeColor;

        _lblCurrent.Text = $"{result.AccuracyAfter:P2}";
        double delta = (result.AccuracyAfter - _baselineAccuracy) * 100;
        _lblCurrentDetail.Text = $"{delta:+0.00;-0.00;0.00} pp vs baseline";
        _lblCurrentDetail.ForeColor = Math.Abs(delta) < 0.00001
            ? MutedText : delta > 0 ? PositiveColor : WarningColor;

        _lblComparison.Text =
            $"Feedback: {result.FeedbackCount:N0}  |  User label: " +
            $"{(correctSentiment ? "Positive" : "Negative")}\n" +
            $"Weights changed: {result.ChangedWeights:N0} / {result.TotalWeights:N0}\n" +
            $"Last accuracy: {result.AccuracyBefore:P2} -> {result.AccuracyAfter:P2}";
        _lblBias.Text = $"Baseline bias: {result.OriginalBias:F6}\n" +
            $"Current bias: {result.UpdatedBias:F6}  |  " +
            $"Delta: {result.BiasDifference:+0.000000;-0.000000;0.000000}";

        _lblInspectorDetail.Text = $"Top {result.TopChanges.Count} changes vs baseline | " +
            $"Parameters changed: {(result.ParametersChanged ? "Yes" : "No")}";

        _gridWeights.Rows.Clear();
        foreach (var change in result.TopChanges)
        {
            _gridWeights.Rows.Add(change.Index, change.Original,
                change.Updated, change.Difference);
        }
        _gridWeights.ClearSelection();
        _gridWeights.Invalidate();
    }

    // Set the busy state of the application, updating the cursor and control availability accordingly.
    private void SetBusy(bool busy)
    {
        _busy = busy;
        UseWaitCursor = busy;
        UpdateControls();
    }

    // Update the enabled state of controls based on the current application state, including readiness, busy status, and user input.
    private void UpdateControls()
    {
        bool available = _ready && !_busy;
        bool hasComment = !string.IsNullOrWhiteSpace(_txtComment.Text);
        bool hasFeedback = _rbPositive.Checked || _rbNegative.Checked;

        _txtComment.Enabled = available;
        _rbPositive.Enabled = available && hasComment;
        _rbNegative.Enabled = available && hasComment;
        SetButtonEnabled(_btnPredict, available && hasComment);
        SetButtonEnabled(_btnRetrain, available && hasComment && hasFeedback);
        // Reset is also available if restoring a damaged checkpoint failed.
        SetButtonEnabled(_btnReset, !_busy);

        _lblHeaderStatus.Text = _busy ? "TRAINING IN PROGRESS" :
            _ready ? "MODEL ACTIVE" : "MODEL NOT READY";
        _lblHeaderStatus.ForeColor = _busy ? WarningColor :
            _ready ? PositiveColor : MutedText;
    }

    // Set the enabled state of a button, updating its appearance and cursor accordingly.
    private static void SetButtonEnabled(Button button, bool enabled)
    {
        button.Enabled = enabled;
        button.BackColor = enabled ? Accent : DisabledSurface;
        button.ForeColor = enabled ? Color.White : DisabledText;
        button.FlatAppearance.BorderColor = enabled ? Accent : Border;
        button.Cursor = enabled ? Cursors.Hand : Cursors.Default;
        button.Invalidate();
    }

    // Update the status label with a message and color, reflecting the current operation or state of the application.
    private void SetStatus(string message, Color color)
    {
        _lblStatus.Text = message;
        _lblStatus.ForeColor = color;
    }

    // Display an error message in the status label and show a message box with the exception details.
    private void ShowError(Exception ex)
    {
        SetStatus(ex.Message, NegativeColor);
        MessageBox.Show(this, ex.Message, "SentimentIQ Error",
            MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    // -------------------- Accessible visual controls --------------------

    // A one-pixel card border separates surfaces without adding layout complexity.
    private sealed class DashboardCard : Panel
    {
        [System.ComponentModel.DesignerSerializationVisibility(
            System.ComponentModel.DesignerSerializationVisibility.Hidden)]
        public bool AccentTop { get; set; }

        protected override void OnPaint(PaintEventArgs e)
        {
            base.OnPaint(e);
            if (ClientSize.Width <= 1 || ClientSize.Height <= 1) return;

            using var pen = new Pen(Form1.Border);
            e.Graphics.DrawRectangle(pen, 0, 0,
                ClientSize.Width - 1, ClientSize.Height - 1);

            if (AccentTop)
            {
                using var brush = new SolidBrush(Form1.AccentText);
                e.Graphics.FillRectangle(brush, 1, 1, ClientSize.Width - 2, 2);
            }
        }
    }

    // WinForms may replace disabled text with an unreadable system colour.
    // Keep the normal native button for enabled states and draw disabled text
    // explicitly. The control is still genuinely disabled and cannot be clicked.
    private sealed class DashboardButton : Button
    {
        protected override void OnPaint(PaintEventArgs e)
        {
            if (Enabled)
            {
                base.OnPaint(e);
                return;
            }

            e.Graphics.Clear(Form1.DisabledSurface);
            ControlPaint.DrawBorder(e.Graphics, ClientRectangle,
                Form1.Border, ButtonBorderStyle.Solid);
            TextRenderer.DrawText(e.Graphics, Text, Font, ClientRectangle,
                Form1.DisabledText, TextFormatFlags.HorizontalCenter |
                TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine |
                TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
        }
    }

    // Preserve native radio-button behavior, including keyboard selection,
    // while making the indicator and label readable on both control states.
    private sealed class DashboardRadio : RadioButton
    {
        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.Clear(BackColor);
            int diameter = Math.Max(12, (int)Math.Round(16 * DeviceDpi / 96f));
            int spacing = Math.Max(5, (int)Math.Round(8 * DeviceDpi / 96f));
            int left = 2;
            int top = (ClientSize.Height - diameter) / 2;
            Color indicatorColor = Enabled
                ? (Checked ? Form1.AccentText : Form1.MutedText) : Form1.DisabledText;

            var oldMode = e.Graphics.SmoothingMode;
            e.Graphics.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            using (var ring = new Pen(indicatorColor, 1.5f))
                e.Graphics.DrawEllipse(ring, left, top, diameter, diameter);

            if (Checked)
            {
                int inset = Math.Max(3, diameter / 4);
                using var dot = new SolidBrush(indicatorColor);
                e.Graphics.FillEllipse(dot, left + inset, top + inset,
                    diameter - 2 * inset, diameter - 2 * inset);
            }
            e.Graphics.SmoothingMode = oldMode;

            int textLeft = left + diameter + spacing;
            var textArea = new Rectangle(textLeft, 0,
                Math.Max(0, ClientSize.Width - textLeft), ClientSize.Height);
            if (textArea.Width > 0)
                TextRenderer.DrawText(e.Graphics, Text, Font, textArea,
                    Enabled ? ForeColor : Form1.DisabledText,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter |
                    TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis |
                    TextFormatFlags.NoPrefix);

            if (Enabled && Focused && ShowFocusCues &&
                ClientSize.Width > 4 && ClientSize.Height > 4)
            {
                ControlPaint.DrawFocusRectangle(e.Graphics,
                    Rectangle.Inflate(ClientRectangle, -2, -2),
                    Form1.PrimaryText, BackColor);
            }
        }

        protected override void OnCheckedChanged(EventArgs e)
        {
            base.OnCheckedChanged(e);
            Invalidate();
        }

        protected override void OnEnabledChanged(EventArgs e)
        {
            base.OnEnabledChanged(e);
            Invalidate();
        }
    }
}
