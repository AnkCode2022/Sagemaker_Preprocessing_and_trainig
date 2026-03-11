import argparse
import pandas as pd
import pickle
import boto3
import json
from urllib.parse import urlparse
from sklearn.metrics import accuracy_score


FEATURES = ["cgpa", "iq", "profile_score"]
TARGET = "placed"


def download_s3_file(s3_path, local_path):

    parsed = urlparse(s3_path)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    s3 = boto3.client("s3")
    s3.download_file(bucket, key, local_path)


def evaluate_model(test_data_path, model_path, output_path):

    print("Downloading test data")

    download_s3_file(test_data_path, "test.csv")

    print("Downloading model")

    download_s3_file(model_path, "model.pkl")

    df = pd.read_csv("test.csv")

    X_test = df[FEATURES]
    y_test = df[TARGET]

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    metrics = {
        "accuracy": accuracy
    }

    with open("evaluation.json", "w") as f:
        json.dump(metrics, f)

    parsed = urlparse(output_path)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/") + "/evaluation.json"

    s3 = boto3.client("s3")
    s3.upload_file("evaluation.json", bucket, key)

    print("Evaluation uploaded to S3")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test-data",
        default="/opt/ml/processing/test/test.csv",
        required=True
    )

    parser.add_argument(
        "--model-path",
        default="/opt/ml/processing/model/model.pkl",
        required=True
    )

    parser.add_argument(
        "--output-path",
        default="/opt/ml/processing/evaluation",
        required=True
    )

    args = parser.parse_args()

    evaluate_model(
        args.test_data,
        args.model_path,
        args.output_path
    )