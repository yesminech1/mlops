
from pathlib import Path

from pipeline_prefect import all, train, evaluate

# Chemin du projet
dossier = Path(__file__).parent

# Déploiement du Flow all
all.from_source(
    source=str(dossier),
    entrypoint="pipeline_prefect.py:all"
).deploy(
    name="ml-pipeline-all",
    work_pool_name="ml-pool"
)

# Déploiement du Flow train
train.from_source(
    source=str(dossier),
    entrypoint="pipeline_prefect.py:train"
).deploy(
    name="ml-pipeline-train",
    work_pool_name="ml-pool"
)

# Déploiement du Flow evaluate
evaluate.from_source(
    source=str(dossier),
    entrypoint="pipeline_prefect.py:evaluate"
).deploy(
    name="ml-pipeline-evaluate",
    work_pool_name="ml-pool"
)

