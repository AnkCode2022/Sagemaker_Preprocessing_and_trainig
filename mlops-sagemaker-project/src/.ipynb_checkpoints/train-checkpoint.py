# import argparse
# import pandas as pd
# import xgboost as xgb
# import pickle


# FEATURES = ["cgpa", "iq", "profile_score"]
# TARGET = "placed"


# def train_model(train_path, model_output):

#     print("Reading training data:", train_path)

#     df = pd.read_csv(train_path)

#     X = df[FEATURES]
#     y = df[TARGET]

#     model = xgb.XGBClassifier(
#         n_estimators=100,
#         max_depth=4,
#         learning_rate=0.1,
#         random_state=42
#     )

#     model.fit(X, y)

#     model_path = f"{model_output}/model.pkl"

#     with open("model.pkl", "wb") as f:
#         pickle.dump(model, f)

#     print("Model training completed")


# if __name__ == "__main__":

#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--train-data",
#         default="s3://placement-project-bkt/processed/train/train.csv"
#     )

#     parser.add_argument(
#         "--model-output",
#         default="s3://placement-project-bkt/model"
#     )

#     args = parser.parse_args()

#     train_model(
#         args.train_data,
#         args.model_output
#     )



import argparse
import pandas as pd
import xgboost as xgb
import pickle
import boto3
from urllib.parse import urlparse


FEATURES = ["cgpa", "iq", "profile_score"]
TARGET = "placed"


def train_model(train_path, model_output):

    print("Reading training data from:", train_path)

    df = pd.read_csv(train_path)

    X = df[FEATURES]
    y = df[TARGET]

    print("Training model...")

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    )

    model.fit(X, y)

    # Save model locally
    local_model_path = "model.pkl"

    with open(local_model_path, "wb") as f:
        pickle.dump(model, f)

    print("Model saved locally as model.pkl")

    # Upload model to S3
    parsed_url = urlparse(model_output)

    bucket = parsed_url.netloc
    key = parsed_url.path.lstrip("/") + "/model.pkl"

    s3 = boto3.client("s3")

    s3.upload_file(local_model_path, bucket, key)

    print(f"Model uploaded to s3://{bucket}/{key}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        # help="S3 path to training data"
        default="/opt/ml/input/data/train/train.csv"
    )

    parser.add_argument(
        "--model-output",
        type=str,
        required=True,
        help="S3 folder to save model",
        default="/opt/ml/model"
    )

    args = parser.parse_args()

    train_model(
        args.train_data,
        args.model_output
    )