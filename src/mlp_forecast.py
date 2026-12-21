
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

from src.neural_models import VolatilityMLP


FEATURE_COLUMNS = [
    "vol_1d",
    "vol_5d",
    "vol_22d",
    "vix_level",
    "volume_change"
]


# 1. Train an MLP and predict future volatility
def predict_mlp(trainData, testData):

    # Reproduce the same initial conditions
    torch.manual_seed(42)

    # Prepare historical training observations
    trainData = trainData.sort_values("date").dropna(
        subset=FEATURE_COLUMNS + ["target_vol_next_5d"]
    ).reset_index(drop=True)

    testData = testData.sort_values("date").copy()

    if testData[
        FEATURE_COLUMNS + ["target_vol_next_5d"]
    ].isna().any().any():
        raise ValueError("Missing values in MLP test data")

    # Reserve the final 20% of training history for validation
    validationSplit = int(len(trainData) * 0.80)

    # Leave a five-observation gap before validation
    fitData = trainData.iloc[:validationSplit - 5].copy()
    validationData = trainData.iloc[validationSplit:].copy()

    if fitData.empty or validationData.empty:
        raise ValueError("Not enough MLP training data")

    # Normalize using only the model-fitting period
    scaler = StandardScaler()

    trainFeatures = scaler.fit_transform(
        fitData[FEATURE_COLUMNS]
    )

    validationFeatures = scaler.transform(
        validationData[FEATURE_COLUMNS]
    )

    testFeatures = scaler.transform(
        testData[FEATURE_COLUMNS]
    )

    # Convert to PyTorch tensors
    trainX = torch.tensor(
        trainFeatures, dtype=torch.float32
    )

    trainY = torch.tensor(
        fitData["target_vol_next_5d"].to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)

    validationX = torch.tensor(
        validationFeatures, dtype=torch.float32
    )

    validationY = torch.tensor(
        validationData["target_vol_next_5d"].to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)

    testX = torch.tensor(
        testFeatures, dtype=torch.float32
    )

    # Create the training DataLoader
    trainDataset = TensorDataset(trainX, trainY)

    trainLoader = DataLoader(
        trainDataset,
        batch_size=32,
        shuffle=True
    )

    # Create a fresh neural network
    model = VolatilityMLP(input_size=len(FEATURE_COLUMNS))

    lossFunction = torch.nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Training configuration
    epochs = 100
    patience = 10

    bestValidationLoss = float("inf")
    epochsWithoutImprovement = 0
    bestModelWeights = None

    # Train the model
    for epoch in range(epochs):

        model.train()

        for batchX, batchY in trainLoader:

            optimizer.zero_grad()

            predictions = model(batchX)

            loss = lossFunction(predictions, batchY)

            loss.backward()

            optimizer.step()

        # Evaluate validation loss
        model.eval()

        with torch.no_grad():
            validationPredictions = model(validationX)

            validationLoss = lossFunction(
                validationPredictions,
                validationY
            ).item()

        # Save the best model
        if validationLoss < bestValidationLoss:

            bestValidationLoss = validationLoss
            epochsWithoutImprovement = 0

            bestModelWeights = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

        else:
            epochsWithoutImprovement += 1

        # Stop if validation performance stops improving
        if epochsWithoutImprovement >= patience:
            break

    # Restore the best model weights
    model.load_state_dict(bestModelWeights)
    model.eval()

    # Predict the test observations
    with torch.no_grad():
        predictions = model(testX).numpy().flatten()

    # Volatility cannot be negative
    predictions = np.maximum(predictions, 0.0)

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid MLP predictions")

    return predictions


# 2. Test the reusable MLP on one SPY walk-forward period
if __name__ == "__main__":

    from src.evaluate import create_walk_forward_splits

    df = pd.read_csv(
        "data/historical_features.csv",
        parse_dates=["date"]
    )

    spyData = df[df["ticker"] == "SPY"].copy()

    # Retrieve the first walk-forward split
    year, trainData, testData = next(
        create_walk_forward_splits(spyData)
    )

    # Train the MLP and generate forecasts
    predictions = predict_mlp(trainData, testData)

    actual = testData["target_vol_next_5d"].to_numpy()

    errors = predictions - actual

    mae = np.abs(errors).mean() * 100
    rmse = np.sqrt((errors ** 2).mean()) * 100

    print(f"\nSPY MLP Walk-Forward Test: {year}")
    print(f"Test observations: {len(predictions)}")
    print(f"MAE: {mae:.4f} percentage points")
    print(f"RMSE: {rmse:.4f} percentage points")
    print(f"Negative predictions: {(predictions < 0).sum()}")
