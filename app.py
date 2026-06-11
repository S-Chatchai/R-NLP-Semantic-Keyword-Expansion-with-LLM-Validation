import streamlit as st
import pandas as pd
import re
import io
import json
from itertools import chain
from sentence_transformers import SentenceTransformer, util
import torch
from pythainlp.tokenize import word_tokenize
import google.generativeai as genai

# ตั้งค่าหน้าจอ Streamlit
st.set_page_config(page_title="AI Keyword Expansion Tool", layout="wide")
st.title("🧠 ระบบขยายคีย์เวิร์ดด้วย Semantic Search และ Gemini AI")
st.write("ค้นหาคำศัพท์ใกล้เคียงด้วยโมเดลภาษา (Embedding) และใช้ Gemini 2.5 Flash ช่วยคลีนกลุ่มคำความหมายสมบูรณ์")

# --- ฟังก์ชันตัวช่วยและการจัดการข้อความ ---
def clean_text(text):
    text = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@[\]^_`{|}~\\|]', '', text)
    text = re.sub(r'[\d๐-๙]', '', text)
    text = re.sub(r'\s+', '', text)
    return text

def generate_ngrams(tokens, n=2):
    return [''.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

# โหลดโมเดล Embedding แบบเก็บ Cache ไว้ออฟไลน์ป้องกันการโหลดซ้ำซ้อน
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', use_auth_token=False)

# --- ส่วนควบคุมบนหน้าจอ UI ---
st.sidebar.header("⚙️ ตั้งค่าระบบ AI")
gemini_key = st.sidebar.text_input("ระบุ Gemini API Key ของคุณ", type="password")
uploaded_file = st.sidebar.file_uploader("อัปโหลดไฟล์ Excel (.xlsx)", type=["xlsx"])

existing_kw_input = st.sidebar.text_input("คีย์เวิร์ดตั้งต้น (แยกด้วยคอมมา)", "ลงทะเบียน, ทวงหนี้, ปรับปรุงหนี้, ผ่อนไม่ได้, ปฏิเสธ")
embedding_threshold = st.sidebar.slider("Embedding Similarity Threshold", 0.50, 1.00, 0.79)
max_rows = st.sidebar.number_input("จำนวนแถวที่ต้องการประมวลผลจากไฟล์", min_value=10, max_value=10000, value=100)

# --- ส่วนการทำงานหลักเมื่อมีไฟล์อัปโหลด ---
if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    st.success(f"📂 โหลดไฟล์สำเร็จ! จำนวนทั้งหมด {len(df)} แถว")
    
    if 'รายละเอียด' not in df.columns:
        st.error("❌ ไม่พบคอลัมน์ 'รายละเอียด' ในไฟล์ที่อัปโหลด")
    else:
        existing_keywords = [k.strip() for k in existing_kw_input.split(",") if k.strip()]
        texts = df['รายละเอียด'].tolist()[:max_rows]
        
        if st.button("🔮 เริ่มวิเคราะห์ขยายคีย์เวิร์ด"):
            if not gemini_key:
                st.error("❌ กรุณากรอก Gemini API Key เพื่อให้ระบบเรียกใช้โมเดลวิเคราะห์ความหมาย")
            else:
                # เชื่อมต่อ API ของ Gemini
                genai.configure(api_key=gemini_key)
                gemini_model = genai.GenerativeModel('gemini-2.5-flash')
                
                # 1. ประมวลผลหาคำใกล้เคียงด้วย Embedding
                with st.spinner("🔄 ขั้นตอนที่ 1: กำลังโหลดโมเดลทางภาษาและประมวลผลความคล้ายคลึง..."):
                    model_st = load_embedding_model()
                    kw_embeddings = model_st.encode(existing_keywords, convert_to_tensor=True)
                    
                    expanded_results = []
                    pair_set = set()
                    batch_size_text = 100
                    
                    for start_text in range(0, len(texts), batch_size_text):
                        batch_texts = texts[start_text:start_text + batch_size_text]
                        all_tokens = []
                        token_map = []
                        
                        for idx, text in enumerate(batch_texts):
                            text_clean = clean_text(str(text))
                            tokens = word_tokenize(text_clean, engine="newmm")
                            bigrams = generate_ngrams(tokens, n=2)
                            trigrams = generate_ngrams(tokens, n=3)
                            ngram_tokens = list(chain(tokens, bigrams, trigrams))
                            
                            all_tokens.extend(ngram_tokens)
                            token_map.extend([idx] * len(ngram_tokens))
                        
                        if not all_tokens:
                            continue
                            
                        token_embeddings = model_st.encode(all_tokens, convert_to_tensor=True, batch_size=64)
                        sims = util.cos_sim(token_embeddings, kw_embeddings)
                        
                        for j, token in enumerate(all_tokens):
                            sim_values = sims[j]
                            max_sim, idx_kw = torch.max(sim_values, dim=0)
                            max_sim = float(max_sim)
                            matched_kw = existing_keywords[idx_kw]
                            
                            if max_sim >= embedding_threshold and token != matched_kw:
                                sentence_idx = token_map[j]
                                sentence = batch_texts[sentence_idx]
                                key_pair = (matched_kw, token)
                                if key_pair not in pair_set:
                                    pair_set.add(key_pair)
                                    expanded_results.append({
                                        "sentence": sentence,
                                        "existing_keyword_matched": matched_kw,
                                        "new_keyword": token,
                                        "similarity": max_sim
                                    })
                                    
                if not expanded_results:
                    st.warning("⚠️ ไม่พบชุดคำใหม่ที่ความหมายผ่านเกณฑ์ ลองปรับค่าเกณฑ์ลดลงลงที่สไลเดอร์")
                else:
                    df_expanded = pd.DataFrame(expanded_results)
                    st.subheader("📋 1. รายการคำดิบที่โมเดลภาษาตรวจพบ (ยังไม่ผ่านการกรองจาก AI)")
                    st.dataframe(df_expanded.head(10))
                    
                    # 2. จัดกลุ่มส่งข้อมูลให้ Gemini ตรวจสอบหลักเกณฑ์ภาษาไทย
                    st.subheader("🤖 2. ผลลัพธ์สุดท้ายหลังจากให้ Gemini 2.5 Flash กรองและจัดกลุ่ม")
                    
                    results_to_save = {}
                    expanded_keywords_by_kw = df_expanded.groupby('existing_keyword_matched')['new_keyword'].apply(set).to_dict()
                    
                    progress_bar = st.progress(0)
                    total_kws = len(expanded_keywords_by_kw)
                    
                    for current_idx, (existing_kw, new_words_set) in enumerate(expanded_keywords_by_kw.items()):
                        if not new_words_set:
                            continue
                            
                        cleaned_words = [re.sub(r'[^ก-๙a-zA-Z]', '', word).strip() for word in new_words_set]
                        cleaned_words = [word for word in cleaned_words if len(word) > 1]
                        unique_words = list(set(cleaned_words))
                        
                        prompt_list = [f'"{word}"' for word in unique_words]
                        
                        prompt = f"""คุณเป็นผู้เชี่ยวชาญภาษาไทย โปรดวิเคราะห์รายการคำต่อไปนี้ว่าคำใดมีความหมายเหมือนหรือใกล้เคียงกับคำว่า "{existing_kw}" ตามหลักเกณฑ์ต่อไปนี้:
รวมคำที่ซ้ำกันหรือคล้ายกัน: หากพบคำที่สะกดคล้ายกันแต่มีความหมายเดียวกัน (เช่น "ลงทะเบียนแอ" และ "ลงทะเบียนแอป") ให้ใช้คำที่สมบูรณ์กว่าเพียงคำเดียว
ความหมายไม่สมบูรณ์: หากพบคำที่ความหมายไม่สมบูรณ์ (เช่น "ว่าลงทะเบียน") ให้ตัดออกเลย
ลบคำที่ไม่สมบูรณ์หรือมีอักขระแปลก: ตัดคำที่ไม่สมบูรณ์ (เช่น "ลงทะเบียน ตัว") หรือคำที่มีอักขระที่ไม่ใช่ตัวอักษรไทยออก
กรองคำที่ไม่เกี่ยวข้อง: ไม่ต้องแสดงคำที่ไม่มีความหมายใกล้เคียงหรือเกี่ยวข้องโดยตรงกับคำว่า "{existing_kw}" ในผลลัพธ์สุดท้าย
***ไม่ต้องสร้างคำใหม่ขึ้นมาเอง

ตรวจสอบคำต่อไปนี้: {', '.join(prompt_list)}

ตอบกลับเฉพาะ JSON format:
{{
  "related_keywords": ["คำที่ผ่านการตรวจสอบแล้ว", ...]
}}
"""
                        try:
                            # ยิงข้อมูลหา Gemini API
                            response = gemini_model.generate_content(prompt)
                            gemini_response_text = response.text.replace('```json', '').replace('```', '').strip()
                            gemini_result = json.loads(gemini_response_text)
                            results_to_save[existing_kw] = gemini_result.get("related_keywords", [])
                        except Exception as e:
                            st.error(f"เกิดข้อผิดพลาดกับคำคีย์เวิร์ด '{existing_kw}': {e}")
                            results_to_save[existing_kw] = []
                            
                        progress_bar.progress((current_idx + 1) / total_kws)
                        
                    st.success("🎉 ระบบ AI คัดกรองและประมวลผลพจนานุกรมใหม่สำเร็จเรียบร้อย!")
                    st.json(results_to_save)
                    
                    # ปุ่มดาวน์โหลดไฟล์พจนานุกรมคำศัพท์ (.json)
                    json_str = json.dumps(results_to_save, ensure_ascii=False, indent=4)
                    st.download_button(
                        label="📥 ดาวน์โหลดพจนานุกรมคำศัพท์ (.json)",
                        data=json_str,
                        file_name="expanded_keywords_gemini.json",
                        mime="application/json"
                    )
else:
    st.info("💡 กรุณาอัปโหลดไฟล์ Excel ที่แถบด้านซ้ายเพื่อเปิดระบบขยายคำสำคัญด้วย AI")
