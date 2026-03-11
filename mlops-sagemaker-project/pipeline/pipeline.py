import sagemaker

from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

from sagemaker.processing import ScriptProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput

from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput

from config.config import *


def create_pipeline():

    session = sagemaker.Session()

    # -----------------------------------
    # Preprocessing Step
    # -----------------------------------

    sklearn_processor = ScriptProcessor(
        image_uri=sagemaker.image_uris.retrieve(
            framework="sklearn",
            region=REGION,
            version="1.0-1"
        ),
        command=["python3"],
        instance_type="ml.m5.large",
        instance_count=1,
        role=ROLE
    )

    preprocessing_step = ProcessingStep(
        name="DataPreprocessing",

        processor=sklearn_processor,

        inputs=[
            ProcessingInput(
                source=RAW_DATA,
                destination="/opt/ml/processing/input"
            )
        ],

        outputs=[
            ProcessingOutput(
                output_name="train_data",
                source="/opt/ml/processing/train",
                destination=PROCESSED_TRAIN
            ),
            ProcessingOutput(
                output_name="test_data",
                source="/opt/ml/processing/test",
                destination=PROCESSED_TEST
            )
        ],

        code="/home/sagemaker-user/mlops-sagemaker-project/src/data_preprocessing.py"
    )

    # -----------------------------------
    # Training Step
    # -----------------------------------

    estimator = Estimator(
        image_uri=sagemaker.image_uris.retrieve(
            framework="xgboost",
            region=REGION,
            version="1.5-1"
        ),
        role=ROLE,
        instance_count=1,
        instance_type="ml.m5.large",
        output_path=MODEL_PATH,
        sagemaker_session=session,

        hyperparameters={
            "objective": "binary:logistic",
            "num_round": 50,
            "max_depth": 5,
            "eta": 0.2,
            "subsample": 0.8,
            "eval_metric": "logloss"
        }
    )

    training_step = TrainingStep(
        name="ModelTraining",
        estimator=estimator,
        inputs={
            "train": TrainingInput(
                s3_data=preprocessing_step.properties.ProcessingOutputConfig
                .Outputs["train_data"].S3Output.S3Uri,
                content_type="text/csv"
            )
        }
    )

    # -----------------------------------
    # Pipeline Definition
    # -----------------------------------

    pipeline = Pipeline(
        name=PROJECT_NAME,

        steps=[
            preprocessing_step,
            training_step
        ],

        sagemaker_session=session
    )

    return pipeline