
# =============================================================================
# نظام تنبؤ نتائج المباريات (Matches3 فقط) - النسخة المعربة مع النتائج الحقيقية
# =============================================================================
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import os
import random

# =============================================================================
# 1. معالجة بيانات matches3.csv
# =============================================================================

def load_data_matches3(filepath):
    print(f"📂 تحميل: {filepath}")
    try:
        df = pd.read_csv(filepath, encoding='latin1')
    except Exception:
        df = pd.read_csv(filepath)
    
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=['home_team', 'away_team', 'score', 'league'])
    
    def parse_result(score_str):
        try:
            # تنظيف النتيجة من أي نصوص زائدة مثل PEN.
            clean_score = str(score_str).split(' ')[0]
            h, a = map(int, clean_score.split(':'))
            if h > a: return 'H'
            elif h == a: return 'D'
            else: return 'A'
        except: return None

    df['result'] = df['score'].map(parse_result)
    df = df.dropna(subset=['result'])
    
    date_col = 'match_datetime' if 'match_datetime' in df.columns else 'match_date'
    dt = pd.to_datetime(df[date_col], errors='coerce')
    df['month'] = dt.dt.month.fillna(1).astype(int)
    df['day_of_week'] = dt.dt.dayofweek.fillna(0).astype(int)
    
    return df

def train_model(df):
    feature_cols = ['league', 'home_team', 'away_team', 'month', 'day_of_week']
    
    le_league = LabelEncoder()
    le_home = LabelEncoder()
    le_away = LabelEncoder()
    
    X = df[feature_cols].copy()
    X['league'] = le_league.fit_transform(X['league'].astype(str))
    X['home_team'] = le_home.fit_transform(X['home_team'].astype(str))
    X['away_team'] = le_away.fit_transform(X['away_team'].astype(str))
    
    y = df['result'].copy()
    le_res = LabelEncoder()
    y_encoded = le_res.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    model.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test))
    
    return {
        'model': model,
        'acc': acc,
        'encoders': {'league': le_league, 'home': le_home, 'away': le_away, 'res': le_res},
        'feature_cols': feature_cols,
        'leagues': sorted(df['league'].unique().tolist()),
        'teams_by_league': {l: sorted(list(set(df[df['league']==l]['home_team'].unique()) | set(df[df['league']==l]['away_team'].unique()))) for l in df['league'].unique()}
    }

# =============================================================================
# 2. الواجهة الرسومية
# =============================================================================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("⚽ متنبئ المباريات الذكي")
        self.root.geometry("950x800")
        self.root.configure(bg="#0d1117")
        
        self.data_info = None
        self.data_full_df = None
        self.current_match_actual = None # لحفظ النتيجة الحقيقية
        
        self._setup_ui()
        
        self.default_paths = [r"data\matches3.csv", "matches3.csv"]
        self.target_file = None
        for p in self.default_paths:
            if os.path.exists(p):
                self.target_file = p
                break
        
        if self.target_file:
            threading.Thread(target=self._auto_start, daemon=True).start()
        else:
            self.status.config(text="❌ لم يتم العثور على ملف البيانات.", fg="#f85149")

    def _setup_ui(self):
        # العنوان
        tk.Label(self.root, text="⚽ نظام التنبؤ بنتائج مباريات كرة القدم", 
                 font=("Segoe UI", 22, "bold"), bg="#0d1117", fg="#58a6ff").pack(pady=20)
        
        self.status = tk.Label(self.root, text="جارٍ تحميل قاعدة البيانات الحقيقية...", 
                               font=("Segoe UI", 11), bg="#0d1117", fg="#8b949e")
        self.status.pack()

        # إطار الإدخال
        input_f = tk.Frame(self.root, bg="#161b22", padx=30, pady=30, highlightbackground="#30363d", highlightthickness=1)
        input_f.pack(pady=30, fill='x', padx=70)
        
        # حقول الخيارات (Combobox)
        tk.Label(input_f, text="اختر الدوري:", font=("Segoe UI", 12, "bold"), bg="#161b22", fg="#e6edf3").grid(row=0, column=0, sticky='w', pady=10)
        self.league_cb = ttk.Combobox(input_f, width=50, state="readonly", font=("Segoe UI", 10))
        self.league_cb.grid(row=0, column=1, padx=15, pady=10)
        self.league_cb.bind("<<ComboboxSelected>>", self._on_league_select)

        tk.Label(input_f, text="فريق الأرض:", font=("Segoe UI", 12, "bold"), bg="#161b22", fg="#e6edf3").grid(row=1, column=0, sticky='w', pady=10)
        self.home_cb = ttk.Combobox(input_f, width=50, state="readonly", font=("Segoe UI", 10))
        self.home_cb.grid(row=1, column=1, padx=15, pady=10)

        tk.Label(input_f, text="فريق الضيف:", font=("Segoe UI", 12, "bold"), bg="#161b22", fg="#e6edf3").grid(row=2, column=0, sticky='w', pady=10)
        self.away_cb = ttk.Combobox(input_f, width=50, state="readonly", font=("Segoe UI", 10))
        self.away_cb.grid(row=2, column=1, padx=15, pady=10)

        # أزرار
        btn_frame = tk.Frame(self.root, bg="#0d1117")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="🔮 توقع الفائز (بالذكاء الاصطناعي)", font=("Segoe UI", 14, "bold"),
                  bg="#238636", fg="white", activebackground="#2ea043",
                  command=self._predict, width=30, cursor="hand2", relief="flat").pack(side="left", padx=10)
        
        tk.Button(btn_frame, text="🎲 مباراة عشوائية جديدة", font=("Segoe UI", 11),
                  bg="#30363d", fg="#e6edf3", command=self._fill_random, width=20, relief="flat", cursor="hand2").pack(side="left", padx=10)
        
        # إطار النتائج
        results_container = tk.Frame(self.root, bg="#0d1117")
        results_container.pack(pady=20, fill='both', expand=True)

        # التوقع
        self.pred_frame = tk.LabelFrame(results_container, text=" توقع الذكاء الاصطناعي ", font=("Segoe UI", 12, "bold"), bg="#0d1117", fg="#58a6ff", padx=20, pady=10)
        self.pred_frame.pack(side="left", fill="both", expand=True, padx=20)
        
        self.result_lbl = tk.Label(self.pred_frame, text="", font=("Segoe UI", 24, "bold"), bg="#0d1117", fg="#FFD700")
        self.result_lbl.pack(pady=10)
        
        self.prob_lbl = tk.Label(self.pred_frame, text="", font=("Segoe UI", 11), bg="#0d1117", fg="#8b949e", justify="left")
        self.prob_lbl.pack()

        # النتيجة الحقيقية
        self.actual_frame = tk.LabelFrame(results_container, text=" النتيجة الحقيقية (من قاعدة البيانات) ", font=("Segoe UI", 12, "bold"), bg="#0d1117", fg="#3fb950", padx=20, pady=10)
        self.actual_frame.pack(side="left", fill="both", expand=True, padx=20)
        
        self.actual_score_lbl = tk.Label(self.actual_frame, text="", font=("Segoe UI", 32, "bold"), bg="#0d1117", fg="#3fb950")
        self.actual_score_lbl.pack(pady=10)
        
        self.actual_res_lbl = tk.Label(self.actual_frame, text="", font=("Segoe UI", 14, "bold"), bg="#0d1117", fg="#e6edf3")
        self.actual_res_lbl.pack()

    def _auto_start(self):
        try:
            df = load_data_matches3(self.target_file)
            self.data_full_df = df
            self.data_info = train_model(df)
            
            self.root.after(0, self._initial_populate)
            self.status.config(text=f"✅ تم تحميل {len(df):,} مباراة. تم تفعيل نظام التنبؤ والتحقق.", fg="#3fb950")
        except Exception as e:
            self.root.after(0, lambda: self.status.config(text=f"❌ خطأ: {e}", fg="#f85149"))

    def _initial_populate(self):
        self.league_cb['values'] = self.data_info['leagues']
        self._fill_random()

    def _fill_random(self):
        if self.data_full_df is None: return
        
        # اختيار مباراة عشوائية وحفظ نتيجتها
        match = self.data_full_df.sample(1).iloc[0]
        self.current_match_actual = {
            'score': match['score'],
            'result': match['result']
        }
        
        # تحديث القوائم
        self.league_cb.set(match['league'])
        self._on_league_select(None)
        self.home_cb.set(match['home_team'])
        self.away_cb.set(match['away_team'])
        
        # مسح النتائج القديمة
        self.result_lbl.config(text="")
        self.prob_lbl.config(text="")
        self.actual_score_lbl.config(text="")
        self.actual_res_lbl.config(text="")

    def _on_league_select(self, event):
        league = self.league_cb.get()
        teams = self.data_info['teams_by_league'].get(league, [])
        self.home_cb['values'] = teams
        self.away_cb['values'] = teams

    def _predict(self):
        if not self.data_info: return
        
        try:
            league = self.league_cb.get()
            home = self.home_cb.get()
            away = self.away_cb.get()
            
            if not league or not home or not away:
                messagebox.showwarning("تنبيه", "يرجى اختيار الفرق أولاً.")
                return

            e = self.data_info['encoders']
            m = self.data_info['model']
            
            l_idx = e['league'].transform([league])[0]
            h_idx = e['home'].transform([home])[0]
            a_idx = e['away'].transform([away])[0]

            X_in = [[l_idx, h_idx, a_idx, 10, 5]]
            pred = m.predict(X_in)[0]
            probs = m.predict_proba(X_in)[0]
            
            res_name = e['res'].inverse_transform([pred])[0]
            names_ar = {'H': 'فوز فريق الأرض 🏠', 'D': 'التعادل 🤝', 'A': 'فوز فريق الضيف ✈️'}
            
            # عرض التوقع
            self.result_lbl.config(text=names_ar.get(res_name, res_name))
            
            p_text = "نسب التوقع:\n"
            for cls, prob in zip(e['res'].classes_, probs):
                p_text += f"• {names_ar.get(cls, cls)}: {prob*100:.1f}%\n"
            self.prob_lbl.config(text=p_text)

            # عرض النتيجة الحقيقية (إذا كانت متوفرة للمباراة المختارة)
            if self.current_match_actual:
                self.actual_score_lbl.config(text=self.current_match_actual['score'])
                act_res = names_ar.get(self.current_match_actual['result'], "")
                self.actual_res_lbl.config(text=f"النتيجة في الواقع: {act_res}")

        except Exception as e:
            messagebox.showerror("خطأ", f"حدث خطأ: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()