import pickle
from pathlib import Path
from src.summarizer import action_aware_summary

artifact_path = Path('model_artifacts/demo_summarizer_config.pkl')
with open(artifact_path, 'rb') as f:
    artifact = pickle.load(f)

example = """Sam: I missed the first half of the group chat. What did we decide?
Lina: We picked the blue design, moved the deadline to Friday, and Sarah will prepare the final file.
Sam: Great, thanks. I will handle the client email."""

print('Loaded artifact:', artifact['model_name'])
print('Example summary:')
print(action_aware_summary(example))
