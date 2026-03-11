# from pipeline.pipeline import create_pipeline

# pipeline = create_pipeline()

# pipeline.upsert()

# execution = pipeline.start()

# print("Pipeline execution started")
# print(execution.arn)

from pipeline.pipeline import create_pipeline
from config.config import ROLE

pipeline = create_pipeline()

pipeline.upsert(role_arn=ROLE)

execution = pipeline.start()

print("Pipeline execution started")
print(execution.arn)