import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import time

nltk.download('stopwords', quiet=True)

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf.pkl', 'rb'))
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

st.set_page_config(page_title="SpamGuard AI", page_icon="shield", layout="wide")

css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; box-sizing: border-box; }
.stApp { background: #060610; overflow-x: hidden; }
.bg-animate {
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    z-index: 0; pointer-events: none; overflow: hidden;
}
.orb {
    position: absolute; border-radius: 50%;
    filter: blur(80px); opacity: 0.25;
    animation: float-orb 12s ease-in-out infinite;
}
.orb1 { width:500px;height:500px;background:#6c63ff;top:-100px;left:-100px;animation-delay:0s; }
.orb2 { width:400px;height:400px;background:#f43f5e;top:50%;right:-150px;animation-delay:-4s; }
.orb3 { width:350px;height:350px;background:#06b6d4;bottom:-100px;left:30%;animation-delay:-8s; }
@keyframes float-orb {
    0%,100%{ transform:translate(0,0) scale(1); }
    33%    { transform:translate(30px,-40px) scale(1.05); }
    66%    { transform:translate(-20px,20px) scale(0.95); }
}
.particles { position:fixed;top:0;left:0;width:100%;height:100%;z-index:0;pointer-events:none; }
.particle {
    position:absolute; width:2px; height:2px;
    background:rgba(108,99,255,0.6); border-radius:50%;
    animation: particle-float linear infinite;
}
@keyframes particle-float {
    0%  { transform:translateY(100vh) translateX(0); opacity:0; }
    10% { opacity:1; }
    90% { opacity:1; }
    100%{ transform:translateY(-100px) translateX(var(--drift)); opacity:0; }
}
.grid-bg {
    position:fixed;top:0;left:0;width:100%;height:100%;
    z-index:0;pointer-events:none;
    background-image:
        linear-gradient(rgba(108,99,255,0.04) 1px, transparent 1px),
        linear-gradient(90deg,rgba(108,99,255,0.04) 1px,transparent 1px);
    background-size:60px 60px;
}
.block-container { position:relative;z-index:1;padding-top:1.5rem !important; }
.navbar {
    display:flex;align-items:center;justify-content:space-between;
    padding:12px 0 24px;
    border-bottom:1px solid rgba(255,255,255,0.06);
    margin-bottom:28px;
    animation:slide-down 0.6s ease both;
}
.logo { font-size:24px;font-weight:800;color:#fff;letter-spacing:-1px; }
.logo span { color:#6c63ff; }
.logo-dot {
    width:8px;height:8px;background:#6c63ff;border-radius:50%;
    display:inline-block;margin-left:2px;margin-bottom:8px;
    animation:pulse-dot 2s ease infinite;
}
@keyframes pulse-dot {
    0%,100%{ box-shadow:0 0 0 0 rgba(108,99,255,0.7); }
    50%    { box-shadow:0 0 0 6px rgba(108,99,255,0); }
}
.nav-pill {
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.08);
    color:#aaa;font-size:11px;padding:5px 14px;border-radius:20px;letter-spacing:0.5px;
}
@keyframes slide-down {
    from{ opacity:0;transform:translateY(-16px); }
    to  { opacity:1;transform:translateY(0); }
}
.stat-card {
    background:rgba(255,255,255,0.03);
    border:1px solid rgba(255,255,255,0.07);
    border-radius:16px;padding:20px 22px;
    transition:border 0.3s,transform 0.3s,background 0.3s;
    animation:fade-up 0.6s ease both;cursor:default;
}
.stat-card:hover {
    border-color:rgba(108,99,255,0.5);
    background:rgba(108,99,255,0.05);
    transform:translateY(-3px);
}
.stat-number {
    font-size:36px;font-weight:800;
    line-height:1;letter-spacing:-1px;transition:transform 0.3s;
}
.stat-card:hover .stat-number { transform:scale(1.08); }
.stat-label { font-size:11px;color:#888;margin-top:6px;text-transform:uppercase;letter-spacing:0.8px; }
@keyframes fade-up {
    from{ opacity:0;transform:translateY(20px); }
    to  { opacity:1;transform:translateY(0); }
}
.input-header {
    font-size:11px;font-weight:600;color:#888;
    text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;
}
.stTextArea > div > div > textarea {
    background:#0d0d1a !important;
    border:1px solid rgba(108,99,255,0.3) !important;
    border-radius:14px !important;
    color:#ffffff !important;
    font-size:15px !important;
    line-height:1.75 !important;
    padding:18px !important;
    caret-color:#6c63ff !important;
    transition:border 0.3s,box-shadow 0.3s !important;
}
.stTextArea > div > div > textarea:focus {
    border-color:rgba(108,99,255,0.8) !important;
    box-shadow:0 0 0 4px rgba(108,99,255,0.15) !important;
}
.stTextArea > div > div > textarea::placeholder {
    color:#444 !important;
}
.stButton > button {
    width:100%;
    background:linear-gradient(135deg,#6c63ff,#a855f7);
    color:white !important;border:none;border-radius:12px;
    padding:14px 32px;font-size:15px;font-weight:700;letter-spacing:0.3px;
    transition:transform 0.2s,box-shadow 0.2s;
    box-shadow:0 4px 20px rgba(108,99,255,0.35);
}
.stButton > button:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 30px rgba(108,99,255,0.5);
}
.stButton > button:active { transform:translateY(0); }
.result-box {
    border-radius:16px;padding:28px;margin-top:20px;
    animation:result-pop 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
    position:relative;overflow:hidden;
}
.result-spam {
    background:rgba(239,68,68,0.08);
    border:1px solid rgba(239,68,68,0.25);
    border-left:4px solid #ef4444;
}
.result-ham {
    background:rgba(34,197,94,0.08);
    border:1px solid rgba(34,197,94,0.2);
    border-left:4px solid #22c55e;
}
@keyframes result-pop {
    from{ opacity:0;transform:scale(0.92) translateY(10px); }
    to  { opacity:1;transform:scale(1) translateY(0); }
}
.result-icon {
    font-size:36px;margin-bottom:10px;
    animation:icon-bounce 0.6s cubic-bezier(0.34,1.56,0.64,1) 0.3s both;
    display:inline-block;
}
@keyframes icon-bounce {
    from{ transform:scale(0);opacity:0; }
    to  { transform:scale(1);opacity:1; }
}
.result-title { font-size:22px;font-weight:800;margin-bottom:4px;letter-spacing:-0.5px; }
.result-sub   { font-size:13px;color:#888;margin-bottom:16px; }
.conf-wrap { margin-top:16px; }
.conf-header {
    display:flex;justify-content:space-between;
    font-size:11px;color:#888;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;
}
.conf-track { background:rgba(255,255,255,0.05);border-radius:999px;height:6px;overflow:hidden; }
.conf-fill {
    height:6px;border-radius:999px;
    animation:fill-bar 1.2s cubic-bezier(0.22,1,0.36,1) 0.4s both;
}
@keyframes fill-bar { from{ width:0 !important; } }
.panel-title {
    font-size:11px;font-weight:600;color:#888;
    text-transform:uppercase;letter-spacing:1px;margin-bottom:18px;
}
.step-item {
    display:flex;gap:14px;align-items:flex-start;
    margin-bottom:18px;animation:fade-up 0.5s ease both;
}
.step-num {
    background:rgba(108,99,255,0.12);border:1px solid rgba(108,99,255,0.2);
    color:#6c63ff;font-size:10px;font-weight:800;
    padding:6px 10px;border-radius:8px;white-space:nowrap;letter-spacing:0.5px;
    transition:background 0.3s,border 0.3s;
}
.step-item:hover .step-num {
    background:rgba(108,99,255,0.25);border-color:rgba(108,99,255,0.5);
}
.step-desc { font-size:13px;color:#777;padding-top:6px;line-height:1.5; }
.example-card {
    background:rgba(255,255,255,0.02);
    border:1px solid rgba(255,255,255,0.06);
    border-radius:12px;padding:18px;margin-top:14px;
}
.ex-spam {
    font-size:12px;color:#f87171;
    background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.15);
    border-radius:8px;padding:10px 14px;margin-bottom:10px;line-height:1.6;
    transition:border 0.3s;
}
.ex-spam:hover { border-color:rgba(239,68,68,0.4); }
.ex-ham {
    font-size:12px;color:#4ade80;
    background:rgba(34,197,94,0.07);border:1px solid rgba(34,197,94,0.15);
    border-radius:8px;padding:10px 14px;line-height:1.6;transition:border 0.3s;
}
.ex-ham:hover { border-color:rgba(34,197,94,0.4); }
.ex-tag {
    font-size:10px;font-weight:700;letter-spacing:0.5px;
    text-transform:uppercase;margin-bottom:4px;
}
.history-item {
    display:flex;justify-content:space-between;align-items:center;
    padding:11px 14px;
    background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.05);
    border-radius:10px;margin-bottom:7px;font-size:12px;
    transition:border 0.2s,background 0.2s;animation:fade-up 0.4s ease both;
}
.history-item:hover {
    border-color:rgba(255,255,255,0.1);
    background:rgba(255,255,255,0.04);
}
.history-text {
    color:#777;flex:1;margin-right:12px;
    overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
.tag-spam {
    background:rgba(239,68,68,0.15);color:#f87171;
    padding:3px 10px;border-radius:20px;
    font-size:10px;font-weight:700;letter-spacing:0.5px;white-space:nowrap;
}
.tag-ham {
    background:rgba(34,197,94,0.15);color:#4ade80;
    padding:3px 10px;border-radius:20px;
    font-size:10px;font-weight:700;letter-spacing:0.5px;white-space:nowrap;
}
#MainMenu, footer, header { visibility:hidden; }
</style>

<div class="bg-animate">
    <div class="orb orb1"></div>
    <div class="orb orb2"></div>
    <div class="orb orb3"></div>
</div>
<div class="grid-bg"></div>
<div class="particles" id="particles"></div>

<script>
(function(){
    var c = document.getElementById('particles');
    if(!c) return;
    for(var i=0;i<30;i++){
        var p = document.createElement('div');
        p.className='particle';
        p.style.cssText='left:'+Math.round(Math.random()*100)+'%;'
            +'animation-duration:'+Math.round(8+Math.random()*12)+'s;'
            +'animation-delay:-'+Math.round(Math.random()*20)+'s;'
            +'--drift:'+Math.round((Math.random()-0.5)*200)+'px;';
        c.appendChild(p);
    }
})();
</script>
"""

st.markdown(css, unsafe_allow_html=True)

# Session state
for key, val in [('history',[]),('total',0),('spam_count',0),('ham_count',0)]:
    if key not in st.session_state:
        st.session_state[key] = val

# Layout
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown(
        '<div class="navbar">'
        '<div class="logo">Spam<span>Guard</span><span class="logo-dot"></span></div>'
        '<div class="nav-pill">v2.0 · AI Powered</div>'
        '</div>',
        unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, num, label, color, delay in [
        (c1, st.session_state.total,      "Analyzed", "#ffffff", "0s"),
        (c2, st.session_state.spam_count, "Spam",     "#ef4444", "0.1s"),
        (c3, st.session_state.ham_count,  "Legit",    "#22c55e", "0.2s"),
    ]:
        with col:
            st.markdown(
                '<div class="stat-card" style="animation-delay:'+delay+'">'
                '<div class="stat-number" style="color:'+color+'">'+str(num)+'</div>'
                '<div class="stat-label">'+label+'</div>'
                '</div>',
                unsafe_allow_html=True)

    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="input-header">Email content</div>', unsafe_allow_html=True)

    email_input = st.text_area("",
        height=220,
        placeholder="Paste the email you want to analyze...",
        label_visibility="collapsed")

    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)

    if st.button("Analyze Email"):
        if not email_input.strip():
            st.warning("Please paste some email content first.")
        else:
            with st.spinner("Scanning..."):
                time.sleep(0.8)

            cleaned    = preprocess(email_input)
            vectorized = vectorizer.transform([cleaned]).toarray()
            result     = model.predict(vectorized)[0]
            proba      = model.predict_proba(vectorized)[0]
            conf       = round(max(proba) * 100, 1)

            st.session_state.total += 1

            if result == 1:
                st.session_state.spam_count += 1
                st.markdown(
                    '<div class="result-box result-spam">'
                    '<div class="result-icon">🚨</div>'
                    '<div class="result-title" style="color:#ef4444">Spam Detected</div>'
                    '<div class="result-sub">This email contains spam or phishing patterns.</div>'
                    '<div class="conf-wrap">'
                    '<div class="conf-header"><span>Confidence</span><span>'+str(conf)+'%</span></div>'
                    '<div class="conf-track">'
                    '<div class="conf-fill" style="width:'+str(conf)+'%;'
                    'background:linear-gradient(90deg,#ef4444,#f97316);"></div>'
                    '</div></div></div>',
                    unsafe_allow_html=True)
                lbl = 'SPAM'
            else:
                st.session_state.ham_count += 1
                st.markdown(
                    '<div class="result-box result-ham">'
                    '<div class="result-icon">✅</div>'
                    '<div class="result-title" style="color:#22c55e">Looks Legitimate</div>'
                    '<div class="result-sub">No spam patterns detected. This email looks safe.</div>'
                    '<div class="conf-wrap">'
                    '<div class="conf-header"><span>Confidence</span><span>'+str(conf)+'%</span></div>'
                    '<div class="conf-track">'
                    '<div class="conf-fill" style="width:'+str(conf)+'%;'
                    'background:linear-gradient(90deg,#22c55e,#06b6d4);"></div>'
                    '</div></div></div>',
                    unsafe_allow_html=True)
                lbl = 'HAM'

            st.session_state.history.append({
                'email': email_input[:55] + '...',
                'result': lbl,
                'confidence': conf
            })

with right:
    st.markdown('<div style="padding-top:88px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">How it works</div>', unsafe_allow_html=True)

    for i, (step, desc) in enumerate([
        ("01  Clean",     "Remove special chars, lowercase, stem words"),
        ("02  Vectorize", "TF-IDF converts text to numeric features"),
        ("03  Predict",   "Trained ML model scores the input"),
        ("04  Result",    "Spam or Ham shown with confidence %"),
    ]):
        st.markdown(
            '<div class="step-item" style="animation-delay:'+str(i*0.1)+'s">'
            '<div class="step-num">'+step+'</div>'
            '<div class="step-desc">'+desc+'</div>'
            '</div>',
            unsafe_allow_html=True)

    st.markdown(
        '<div class="example-card">'
        '<div class="panel-title" style="margin-bottom:12px;">Try these</div>'
        '<div class="ex-spam"><div class="ex-tag">Spam</div>'
        '"Win a FREE iPhone! Click NOW before offer expires!"'
        '</div>'
        '<div class="ex-ham"><div class="ex-tag">Ham</div>'
        '"Hi, confirming our meeting tomorrow at 3pm. See you then!"'
        '</div></div>',
        unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Recent</div>', unsafe_allow_html=True)
        for item in reversed(st.session_state.history[-4:]):
            tag = '<span class="tag-spam">SPAM</span>' if item['result'] == 'SPAM' \
                  else '<span class="tag-ham">HAM</span>'
            st.markdown(
                '<div class="history-item">'
                '<span class="history-text">'+item['email']+'</span>'
                +tag+
                '</div>',
                unsafe_allow_html=True)