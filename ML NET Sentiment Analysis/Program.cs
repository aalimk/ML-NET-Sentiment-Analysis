using Microsoft.ML;
using Microsoft.ML.Data;

namespace ML_NET_Sentiment_Analysis
{
    internal class Program
    {
        public class SentimentData
        {
            [LoadColumn(0)]
            public string SentimentText { get; set; }
            [LoadColumn(1)]
            public string Label { get; set; }
        }

        public class SentimentPrediction
        {
            public string PredictedLabel { get; set; }
        }

        static void Main(string[] args)
        {
            string sentimentDataFolder = Path.Combine(Environment.CurrentDirectory, "sentiment_data");
            string inputFilePath = Path.Combine(sentimentDataFolder, "yelp_labelled.txt"); 

            var mlContext = new MLContext();
            var dataView = mlContext.Data.LoadFromTextFile<SentimentData>(inputFilePath);

            var trainTestSplit = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
            var trainSet = trainTestSplit.TrainSet;
            var testSet = trainTestSplit.TestSet;

            var trainingPipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Text.FeaturizeText(outputColumnName: "Features", inputColumnName: nameof(SentimentData.SentimentText)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(labelColumnName: "Label", featureColumnName: "Features")
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
            );

            var trainedModel = trainingPipeline.Fit(trainSet);

            var predictions = trainedModel.Transform(testSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, "Label");

            Console.WriteLine($"Macro accuracy: {metrics.MacroAccuracy:P2}");
            Console.WriteLine($"Micro accuracy: {metrics.MicroAccuracy:P2}");
            Console.WriteLine($"Log loss: {metrics.LogLoss:P2}");

            var modelPath = "sentiment_model.zip";
            mlContext.Model.Save(trainedModel, dataView.Schema, modelPath);

            var loadedModel = mlContext.Model.Load(modelPath, out var inputSchema);
            var predictionEngine = mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(loadedModel);

            Console.WriteLine("Enter text for analysis or exit to end:");
            Console.Write("> ");
            string? userInput = Console.ReadLine();

            while (!userInput.Equals("exit", StringComparison.OrdinalIgnoreCase))
            {
                var input = new SentimentData { SentimentText = userInput };
                var predictionResult = predictionEngine.Predict(input);
                string label = (predictionResult.PredictedLabel.Equals("1")) ? "Positive" : "Negative";
                Console.WriteLine($"Predicted sentiment: {label}");
                
                Console.Write("> ");
                userInput = Console.ReadLine();
            }
        }
    }
}
