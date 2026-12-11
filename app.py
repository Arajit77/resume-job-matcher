from flask import Flask, render_template, request, jsonify      # CHANGED: flask instead of streamlit
from sklearn .feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag


# Download NLTK resources

nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger_eng")


app = Flask(__name__)                                           # CHANGED: replaces st.set_page_config / sidebar / markdown


                # helper function


def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reder=PyPDF2.PdfReader(uploaded_file)
        text=""
        for page in pdf_reder.pages:
            text=text+(page.extract_text() or "")               # CHANGED: "or ''" avoids crash on empty pages
        return text
    except Exception as e:
        print(f"Error reading PDF:{e}")                         # CHANGED: st.error -> print
        return ""
    
    
def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-zA-Z\s]','',text)
    text=re.sub(r'\s+',' ',text).strip()
    return text


def  remove_stopwords(text):
    stop_words=set(stopwords.words('english'))
    words=word_tokenize(text)
    return " ".join([word for word in words if word not in stop_words])


def calculate_similarity(resume_text,job_description):
    resume_processed=remove_stopwords(clean_text(resume_text))
    job_processed=remove_stopwords(clean_text(job_description))
    vectorizer=TfidfVectorizer()
    tfidf_matrix=vectorizer.fit_transform([resume_processed,job_processed])
    score=cosine_similarity(tfidf_matrix[0:1],tfidf_matrix[1:2])[0][0]*100
    return round(score,2),resume_processed,job_processed


# NEW: small helper for the matched / missing keyword chips
def keyword_analysis(resume_processed,job_processed,num_keywords=25):
    job_top=[w for w,_ in Counter(w for w in job_processed.split() if len(w)>2).most_common(num_keywords)]
    resume_words=set(resume_processed.split())
    matched=[w for w in job_top if w in resume_words]
    missing=[w for w in job_top if w not in resume_words]
    return matched,missing


# NEW: message + color (same thresholds as your if/elif/else)
def get_verdict(score):
    if score<40:
        return "Low match","Low Match, consider tailoring your resume more closely.","#ff4b4b"
    elif score<70:
        return "Good match","Good Match. Your resume aligns fairly well.","#ffa726"
    else:
        return "Excellent match","Excellent Match! Your resume strongly aligns.","#0f9d58"

# def extract_keywords(text,num_keywords=10):
#     words=word_tokenize(text)
#     words=[w for w in words if len(w)>2]
#     tagged_words=pos_tag(words)
#     nouns=[w for w,pos in tagged_words if pos.startswith('NN') or pos.startswith('JJ')]
#     word_freq=Counter(nouns)
#     return word_freq.most_common(num_keywords)


                    # Routes  (CHANGED: replaces your main() function)

@app.route("/")                                                 # opens index.html
def home():
    return render_template("index.html")


@app.route("/analyze",methods=["POST"])                         # same steps as your old "Analyze Match" button
def analyze():
    uploaded_file=request.files.get("resume")                   # was st.file_uploader
    job_description=request.form.get("job_description","")      # was st.text_area

    if not uploaded_file:
        return jsonify(error="Please upload your resume"),400
    if not job_description.strip():
        return jsonify(error="Please paste the job description"),400

    resume_text=extract_text_from_pdf(uploaded_file)
    if not resume_text:
        return jsonify(error="could not extract text from pdf. please try another pdf"),400

    # calculate similarity  (your function, unchanged)
    similarity_score,resume_processed,job_processed=calculate_similarity(resume_text,job_description)

    matched,missing=keyword_analysis(resume_processed,job_processed)
    label,advice,color=get_verdict(similarity_score)

    return jsonify(score=similarity_score,label=label,advice=advice,color=color,
                   matched=matched,missing=missing,resume_text=resume_text)


if __name__ == "__main__":
    app.run(debug=False)
