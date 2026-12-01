import numpy as np
import os
from text_analysis import ngram_from_text, ngram_frequencies, cosine_similarity

N = 3
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HUMAN_PATH = os.path.join(BASE_DIR, 'data', 'human')
AI_PATH = os.path.join(BASE_DIR, 'data', 'ai')

# Load matching article pairs.
human_texts = []
ai_texts = []
human_files = sorted(f for f in os.listdir(HUMAN_PATH) if f.endswith('.txt'))
ai_files = sorted(f for f in os.listdir(AI_PATH) if f.endswith('.txt'))
if human_files != ai_files:
    raise ValueError('Human and AI articles must have matching filenames.')
if len(human_files) < 2:
    raise ValueError('At least two article pairs are required.')
for filename in human_files:
    with open(os.path.join(HUMAN_PATH, filename), encoding='utf-8') as file:
        human_texts.append(file.read())
    with open(os.path.join(AI_PATH, filename), encoding='utf-8') as file:
        ai_texts.append(file.read())

# Calculate n-gram frequencies.
human_counts = []
ai_counts = []
for text in human_texts:
    human_counts.append(ngram_frequencies(text, N))
for text in ai_texts:
    ai_counts.append(ngram_frequencies(text, N))
if any(not counts for counts in human_counts + ai_counts):
    raise ValueError('Each article must contain at least one n-gram.')

# Compare AI-AI, human-human and AI-human across different pairs.
ai_ai = []
human_human = []
ai_human = []
for i in range(len(ai_counts)):
    for j in range(i + 1, len(ai_counts)):
        ai_ai.append(cosine_similarity(ai_counts[i], ai_counts[j]))
        human_human.append(cosine_similarity(human_counts[i], human_counts[j]))
    for j in range(len(human_counts)):
        if i != j:
            ai_human.append(cosine_similarity(ai_counts[i], human_counts[j]))

mean_ai_ai = np.mean(ai_ai)
mean_human_human = np.mean(human_human)
mean_ai_human = np.mean(ai_human)
print('PAIRWISE COSINE SIMILARITY')
print('AI-AI:', mean_ai_ai)
print('AI-Human:', mean_ai_human)
print('Human-Human:', mean_human_human)
if mean_ai_ai > mean_human_human:
    print('H2a: The results support H2a descriptively for n-grams.')
else:
    print('H2a: The expected difference was not observed.')
if mean_ai_ai > mean_ai_human > mean_human_human:
    print('H2b: The expected ordering was observed for n-grams.')
else:
    print('H2b: The expected ordering was not observed.')

# Leave-one-pair-out cross-validation.
predictions = []
actual_labels = []
ai_indices = []
for i in range(len(human_counts)):
    training_human = []
    training_ai = []
    for j in range(len(human_counts)):
        if i != j:
            training_human.append(human_counts[j])
            training_ai.append(ai_counts[j])
    test_texts = [human_counts[i], ai_counts[i]]
    test_labels = ['human', 'ai']
    for k in range(len(test_texts)):
        test_text = test_texts[k]
        human_similarities = []
        ai_similarities = []
        for counts in training_human:
            human_similarities.append(cosine_similarity(test_text, counts))
        for counts in training_ai:
            ai_similarities.append(cosine_similarity(test_text, counts))
        ai_index = np.mean(ai_similarities) - np.mean(human_similarities)
        if ai_index > 0:
            prediction = 'ai'
        else:
            prediction = 'human'
        predictions.append(prediction)
        actual_labels.append(test_labels[k])
        ai_indices.append(ai_index)

correct = 0
for i in range(len(predictions)):
    if predictions[i] == actual_labels[i]:
        correct += 1
accuracy = correct / len(predictions)
print('\nCLASSIFICATION RESULTS')
for i in range(len(predictions)):
    print('Article:', human_files[i // 2], '| Actual:', actual_labels[i],
          '| Predicted:', predictions[i], '| AI index:', round(ai_indices[i], 4))
print('Correct predictions:', correct)
print('Total predictions:', len(predictions))
print('Accuracy:', round(accuracy * 100, 2), '%')
print('Chance level: 50%')
if accuracy > 0.5:
    print('Accuracy is above chance level (descriptive only).')
elif accuracy == 0.5:
    print('Accuracy is equal to chance level.')
else:
    print('Accuracy is below chance level.')
