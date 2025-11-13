
import pandas as pd
import nltk
import re
import os
from newspaper import Article
import requests
from bs4 import BeautifulSoup
import time

nltk.download('punkt')

input_file = "Input.xlsx"
df_input = pd.read_excel(input_file)

os.makedirs("articles_text", exist_ok=True)

#EXTRACT ARTICLE TEXT
def extract_article(url):
    for attempt in range(3):  
        try:
            article = Article(url)
            article.download()
            article.parse()
            text = article.title + " " + article.text
            if len(text.strip()) > 200:  
                return text
            else:
                raise ValueError("Too short, retrying fallback...")
        except Exception as e:
            print(f" Attempt {attempt+1} failed for {url}: {e}")
            time.sleep(3)  
    # Fallback to BeautifulSoup
    try:
        print(f"Using fallback extractor for {url}")
        headers = {'User-Agent': 'Mozilla/5.0'}
        res = requests.get(url, headers=headers, timeout=20)
        soup = BeautifulSoup(res.content, "html.parser")

        title = soup.find("h1").get_text(strip=True) if soup.find("h1") else ""
        text = " ".join([p.get_text(strip=True) for p in soup.find_all("p")])
        return title + " " + text
    except Exception as e:
        print(f"Fallback failed for {url}: {e}")
        return ""

#LOAD STOPWORDS
stopwords = set()
for root, dirs, files in os.walk("StopWords"):
    for file in files:
        path = os.path.join(root, file)
        with open(path, "r", encoding="utf-8", errors='ignore') as f:
            for word in f:
                stopwords.add(word.strip().lower())


#LOAD MASTER DICTIONARY
positive_words = set()
negative_words = set()
for root, dirs, files in os.walk("MasterDictionary"):
    for file in files:
        path = os.path.join(root, file)
        if "positive" in file.lower():
            with open(path, "r", encoding="utf-8", errors='ignore') as f:
                for word in f:
                    positive_words.add(word.strip().lower())
        elif "negative" in file.lower():
            with open(path, "r", encoding="utf-8", errors='ignore') as f:
                for word in f:
                    negative_words.add(word.strip().lower())


#HELPER FUNCTIONS
def clean_text(text):
    text = re.sub(r'[^A-Za-z\s]', '', text)
    words = text.lower().split()
    words = [w for w in words if w not in stopwords]
    return words

def count_syllables(word):
    word = word.lower()
    vowels = "aeiou"
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith(("es", "ed")):
        count -= 1
    if count == 0:
        count = 1
    return count

def sentiment_scores(words):
    pos = sum(1 for w in words if w in positive_words)
    neg = sum(1 for w in words if w in negative_words)
    polarity = (pos - neg) / ((pos + neg) + 1e-6)
    subjectivity = (pos + neg) / (len(words) + 1e-6)
    return pos, neg, polarity, subjectivity

def readability_metrics(text, words):
    sentences = nltk.sent_tokenize(text)
    num_sentences = len(sentences)
    num_words = len(words)

    avg_sentence_len = num_words / num_sentences if num_sentences > 0 else 0

    complex_words = [w for w in words if count_syllables(w) > 2]
    percent_complex = len(complex_words) / num_words if num_words > 0 else 0

    fog_index = 0.4 * (avg_sentence_len + percent_complex)

    return avg_sentence_len, percent_complex, fog_index, len(complex_words), num_words

def extra_features(text, words):
    pronouns = re.findall(r'\b(I|we|my|ours|us)\b', text, flags=re.I)
    avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
    syllables_per_word = sum(count_syllables(w) for w in words) / len(words) if words else 0
    return len(pronouns), avg_word_len, syllables_per_word


#PROCESS EACH URL
output_data = []

for i, row in df_input.iterrows():
    url_id = row["URL_ID"]
    url = row["URL"]
    print(f"Processing {url_id}...")

    text = extract_article(url)
    if not text.strip():
        print(f" Skipping {url_id} (no text found)")
        continue

    with open(f"articles_text/{url_id}.txt", "w", encoding="utf-8") as f:
        f.write(text)

    words = clean_text(text)
    pos, neg, polarity, subjectivity = sentiment_scores(words)
    avg_sent_len, pct_complex, fog, complex_count, word_count = readability_metrics(text, words)
    pronouns, avg_word_len, syllable_word = extra_features(text, words)


    output_data.append([
        url_id, url, pos, neg, polarity, subjectivity,
        avg_sent_len, pct_complex, fog, avg_sent_len,
        complex_count, word_count, syllable_word,
        pronouns, avg_word_len
    ])


#SAVE OUTPUT TO EXCEL
columns = [
    "URL_ID", "URL", "POSITIVE SCORE", "NEGATIVE SCORE", "POLARITY SCORE",
    "SUBJECTIVITY SCORE", "AVG SENTENCE LENGTH", "PERCENTAGE OF COMPLEX WORDS",
    "FOG INDEX", "AVG NUMBER OF WORDS PER SENTENCE", "COMPLEX WORD COUNT",
    "WORD COUNT", "SYLLABLE PER WORD", "PERSONAL PRONOUNS", "AVG WORD LENGTH"
]

df_output = pd.DataFrame(output_data, columns=columns)
df_output.to_excel("output.xlsx", index=False)

print("\nAnalysis Complete! File saved as 'output.xlsx'")
