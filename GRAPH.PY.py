import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("reviews_dataset.csv")

# --- 1. Label Distribution Pie Chart ---
label_counts = df['label'].value_counts()
plt.figure(figsize=(6,6))
plt.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', colors=['#4CAF50', '#FF5722'])
plt.title('Distribution of Genuine vs Fake Reviews')
plt.savefig('label_distribution.png')
plt.show()

# --- 2. Word Cloud - Genuine Reviews ---
genuine_reviews = " ".join(df[df['label'] == 'genuine']['review'])
wordcloud_genuine = WordCloud(width=800, height=400, background_color='white').generate(genuine_reviews)
plt.figure(figsize=(10,5))
plt.imshow(wordcloud_genuine, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud - Genuine Reviews')
plt.savefig('wordcloud_genuine.png')
plt.show()

# --- 3. Word Cloud - Fake Reviews ---
fake_reviews = " ".join(df[df['label'] == 'fake']['review'])
wordcloud_fake = WordCloud(width=800, height=400, background_color='white').generate(fake_reviews)
plt.figure(figsize=(10,5))
plt.imshow(wordcloud_fake, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud - Fake Reviews')
plt.savefig('wordcloud_fake.png')
plt.show()
