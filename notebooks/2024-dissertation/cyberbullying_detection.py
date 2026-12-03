####### Impoting the Libraries

# Data Manipulation
import pandas as pd

# Data Visualization
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Text Processing
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from collections import Counter

# Data Preprocessing
from tf_keras.preprocessing.text import Tokenizer
from tf_keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from tf_keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import logging

# Model Training
from tf_keras.models import Sequential
from tf_keras.layers import Embedding, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Bidirectional, LSTM
from tf_keras.callbacks import EarlyStopping, ModelCheckpoint

# Model Evaluation
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
import shap
import seaborn as sns
import matplotlib.pyplot as plt


######### Load and Inspect the Dataset

# Load the Dataset
df = pd.read_csv('cyberbullying_tweets.csv')

# Display basic information about the dataset
print(df.info())
print(df.columns)
print(df['cyberbullying_type'].value_counts())


######### Exploratory Data Analysis (EDA)

# Distribution of Tweet Lengths
# Length of tweets
df['tweet_length'] = df['tweet_text'].apply(len)

# Plot the distribution of tweet lengths
plt.figure(figsize=(10, 6))
sns.histplot(df['tweet_length'], bins=50, kde=True)
plt.title('Distribution of Tweet Lengths')
plt.xlabel('Tweet Length')
plt.ylabel('Frequency')
plt.show()

# Boxplot of tweet lengths by cyberbullying type
plt.figure(figsize=(10, 6))
sns.boxplot(x='cyberbullying_type', y='tweet_length', data=df)
plt.title('Tweet Lengths by Cyberbullying Type')
plt.xlabel('Cyberbullying Type')
plt.ylabel('Tweet Length')
plt.xticks(rotation=45)
plt.show()

# Word Clouds and Bigrams
# Function to generate and plot word cloud
def plot_wordcloud(data, title):
    wordcloud = WordCloud(width=800, height=400, max_font_size=100, max_words=100, background_color='white').generate(' '.join(data))
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(title, fontsize=20)
    plt.axis('off')
    plt.show()

# Function to plot top bigrams
def plot_top_ngrams(corpus, title, n=2, top_k=20):
    vectorizer = CountVectorizer(ngram_range=(n, n), stop_words='english').fit(corpus)
    bag_of_words = vectorizer.transform(corpus)
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(word, sum_words[0, idx]) for word, idx in vectorizer.vocabulary_.items()]
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)[:top_k]
    top_df = pd.DataFrame(words_freq, columns=['Bigram', 'Frequency'])

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Frequency', y='Bigram', data=top_df)
    plt.title(title)
    plt.xlabel('Frequency')
    plt.ylabel('Bigram')
    plt.show()

# Generate word clouds and bigrams for each cyberbullying type
cyberbullying_types = df['cyberbullying_type'].unique()
for cb_type in cyberbullying_types:
    subset = df[df['cyberbullying_type'] == cb_type]
    plot_wordcloud(subset['tweet_text'], f'Word Cloud for {cb_type} Tweets')
    plot_top_ngrams(subset['tweet_text'], f'Top Bigrams for {cb_type} Tweets')

# Common Words and Sentiment Analysis
# Function to get most common words
def get_most_common_words(corpus, n=20):
    words = ' '.join(corpus).split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return Counter(words).most_common(n)

# Plot most common words for each cyberbullying type
for cb_type in cyberbullying_types:
    subset = df[df['cyberbullying_type'] == cb_type]
    common_words = get_most_common_words(subset['tweet_text'])
    words_df = pd.DataFrame(common_words, columns=['Word', 'Frequency'])

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Frequency', y='Word', data=words_df)
    plt.title(f'Most Common Words in {cb_type} Tweets')
    plt.xlabel('Frequency')
    plt.ylabel('Word')
    plt.show()

# TF-IDF Terms
# Function to get top n TF-IDF terms
def get_top_tfidf_terms(corpus, n=20):
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X = vectorizer.fit_transform(corpus)
    tfidf_df = pd.DataFrame(X.T.toarray(), index=vectorizer.get_feature_names_out())
    return tfidf_df.sum(axis=1).sort_values(ascending=False).head(n)

# Plot top TF-IDF terms for each cyberbullying type
for cb_type in cyberbullying_types:
    subset = df[df['cyberbullying_type'] == cb_type]
    top_tfidf = get_top_tfidf_terms(subset['tweet_text'])

    plt.figure(figsize=(10, 6))
    top_tfidf.plot(kind='bar')
    plt.title(f'Top TF-IDF Terms in {cb_type} Tweets')
    plt.xlabel('Term')
    plt.ylabel('TF-IDF Score')
    plt.show()

####### Data Pre-processing
# Data Pre-processing
def preprocess_data(df, max_words=5000, max_len=100):
    df['tweet_length'] = df['tweet_text'].apply(len)
    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(df['tweet_text'])
    sequences = tokenizer.texts_to_sequences(df['tweet_text'])
    padded_sequences = pad_sequences(sequences, maxlen=max_len)
    label_encoder = LabelEncoder()
    integer_encoded = label_encoder.fit_transform(df['cyberbullying_type'])
    one_hot_encoded_labels = to_categorical(integer_encoded)
    X_train, X_val, y_train, y_val = train_test_split(padded_sequences, one_hot_encoded_labels, test_size=0.2, random_state=42)
    logging.info(f"Data shapes - X_train: {X_train.shape}, X_val: {X_val.shape}, y_train: {y_train.shape}, y_val: {y_val.shape}")
    return X_train, X_val, y_train, y_val, tokenizer, label_encoder

X_train, X_val, y_train, y_val, tokenizer, label_encoder = preprocess_data(df)


##### Model Definitions
# Model Definitions
from tf_keras.models import Sequential
from tf_keras.layers import Embedding, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, LSTM, Bidirectional

def create_cnn_model(input_dim, output_dim, input_length):
    model = Sequential([
        Embedding(input_dim=input_dim, output_dim=output_dim, input_length=input_length),
        Conv1D(filters=128, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(6, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def create_rnn_model(input_dim, output_dim, input_length):
    model = Sequential([
        Embedding(input_dim=input_dim, output_dim=output_dim, input_length=input_length),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.5),
        Bidirectional(LSTM(128)),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(6, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

####### Model Training

from tf_keras.callbacks import EarlyStopping, ModelCheckpoint

def train_model(model, X_train, y_train, X_val, y_val, model_name):
    try:
        early_stopping = EarlyStopping(monitor='val_loss', patience=3)
        model_checkpoint = ModelCheckpoint(f'{model_name}.h5', save_best_only=True, monitor='val_loss', mode='min')
        history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_val, y_val), callbacks=[early_stopping, model_checkpoint])
        logging.info(f"{model_name} model trained successfully")
        return history
    except Exception as e:
        logging.error(f"Error during training {model_name} model: {e}")

cnn_model = create_cnn_model(input_dim=5000, output_dim=128, input_length=100)
train_model(cnn_model, X_train, y_train, X_val, y_val, 'cnn_model')

rnn_model = create_rnn_model(input_dim=5000, output_dim=128, input_length=100)
train_model(rnn_model, X_train, y_train, X_val, y_val, 'rnn_model')

######## Model Evaluation

def evaluate_model(model, X_val, y_val, model_name):
    try:
        model.load_weights(f'{model_name}.h5')
        predictions = model.predict(X_val)
        predicted_classes = predictions.argmax(axis=1)
        y_val_classes = y_val.argmax(axis=1)
        accuracy = accuracy_score(y_val_classes, predicted_classes)
        precision = precision_score(y_val_classes, predicted_classes, average='weighted')
        recall = recall_score(y_val_classes, predicted_classes, average='weighted')
        f1 = f1_score(y_val_classes, predicted_classes, average='weighted')
        roc_auc = roc_auc_score(y_val, predictions, multi_class='ovo')
        logging.info(f'{model_name} Model - Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1-Score: {f1}, ROC-AUC: {roc_auc}')
        print(f'{model_name} Model - Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1-Score: {f1}, ROC-AUC: {roc_auc}')
        print(f'{model_name} Classification Report:')
        print(classification_report(y_val_classes, predicted_classes, target_names=label_encoder.classes_))
        cm = confusion_matrix(y_val_classes, predicted_classes)
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
        plt.title(f'{model_name} Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()
        fpr, tpr, _ = roc_curve(y_val.ravel(), predictions.ravel())
        roc_auc = auc(fpr, tpr)
        plt.figure()
        lw = 2
        plt.plot(fpr, tpr, color='darkorange', lw=lw, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} ROC Curve')
        plt.legend(loc="lower right")
        plt.show()
    except Exception as e:
        logging.error(f"Error during evaluating {model_name} model: {e}")

evaluate_model(cnn_model, X_val, y_val, 'cnn_model')
evaluate_model(rnn_model, X_val, y_val, 'rnn_model')

# ##### Model Interpretation
def interpret_model_with_shap(model, X_val_sample, model_name):
    try:
         explainer = shap.KernelExplainer(model.predict, X_val_sample[:100])
         shap_values = explainer.shap_values(X_val_sample[:10])
         shap.summary_plot(shap_values, X_val_sample[:10])
         logging.info(f"SHAP interpretation for {model_name} completed")
    except Exception as e:
         logging.error(f"Error during SHAP interpretation for {model_name}: {e}")

# Select a sample of the validation data for interpretation
X_val_sample = X_val[:100]

# Interpret CNN and RNN Models
interpret_model_with_shap(cnn_model, X_val_sample, 'cnn_model')
interpret_model_with_shap(rnn_model, X_val_sample, 'rnn_model')


