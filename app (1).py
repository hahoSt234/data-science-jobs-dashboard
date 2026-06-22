import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast # مكتبة سحرية لتحويل النصوص إلى قوائم حقيقية

# Set professional layout and page title
st.set_page_config(page_title="Data Science Jobs Analysis 2025", layout="wide")
sns.set_theme(style="whitegrid")

# 1. Main Dashboard Header
st.title("📊 Data Science Careers: Statistical Salary & Skill Intelligence Dashboard")
st.markdown("""
**Executive Summary:** This interactive platform delivers production-grade data insights into the 2025 Data Science job market. 
By applying rigorous statistical filtering ($IQR$) and structural data manipulation, the dashboard uncovers the true dynamics of industry compensations and skill demand.
""")
st.markdown("---")

# 2. Optimized Data Pipeline
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("data_science_job_posts_2025.csv")
    
    # Imputation for Missing Categorical Values
    categorical_cols = ['status', 'seniority_level', 'company', 'job_title']
    for col in categorical_cols:
        df[col] = df[col].fillna('Not Specified')
    
    # Regex Extraction & Type Conversion for Salaries
    df['salary'] = df['salary'].astype(str).str.extract(r'(\d[\d,]*)')[0]
    df['salary'] = df['salary'].str.replace(',', '')
    df['salary'] = pd.to_numeric(df['salary'], errors='coerce')
    df = df.dropna(subset=['salary'])
    
    # IQR Filtering for Outliers
    q1 = df['salary'].quantile(0.25)
    q3 = df['salary'].quantile(0.75)
    iqr = q3 - q1
    df_filtered = df[(df['salary'] >= q1 - 1.5 * iqr) & (df['salary'] <= q3 + 1.5 * iqr)].copy()
    
    # الحل الجذري: تحويل النص إلى قائمة حقيقية قبل عمل الـ Explode
    def safe_parse_skills(skills_str):
        try:
            # إذا كان النص يبدأ بـ [ وينتهي بـ ] نحوله لقائمة فعليّة
            return ast.literal_eval(skills_str)
        except:
            # إذا فشل أو كان النص ملخبط يفصله بالفواصل العادية
            return [s.strip() for s in str(skills_str).replace('[','').replace(']','').replace("'",'').split(',')]

    # تطبيق الفانكشن الذكية وتفكيك المهارات
    df_filtered['skills_list'] = df_filtered['skills'].apply(safe_parse_skills)
    df_exploded = df_filtered.explode('skills_list')
    df_exploded['skills_list'] = df_exploded['skills_list'].str.strip().str.title()
    
    # استبعاد الكلمات الفارغة أو غير المفيدة
    df_exploded = df_exploded[~df_exploded['skills_list'].isin(['', 'None', 'Not Specified', 'Nan'])]
    
    return df_filtered, df_exploded

try:
    df_filtered, df_exploded = load_and_clean_data()
    
    # Tabs Layout
    tab1, tab2, tab3 = st.tabs(["💰 Macro Salary Distribution", "📈 Skill Metrics & Market Demand", "📋 Verified Clean Dataset"])
    
    with tab1:
        st.subheader("💡 Distribution of Cleaned Market Salaries")
        st.write("Outliers removed via $IQR$ criteria to safeguard descriptive statistics from extreme value distortion.")
        
        col_box1, col_box2 = st.columns(2)
        
        with col_box1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.boxplot(y=df_filtered['salary'], ax=ax1, color='#1f77b4', width=0.4)
            ax1.set_title("Overall Salary Distribution (Cleaned)", fontsize=11, fontweight='bold')
            ax1.set_ylabel("Annual Salary (USD)", fontsize=10)
            ax1.set_xlabel("All Job Postings", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig1)
            
        with col_box2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.boxplot(data=df_filtered, x='status', y='salary', ax=ax2, palette='Blues_r')
            ax2.set_title("Salary Distribution by Employment Status", fontsize=11, fontweight='bold')
            ax2.set_xlabel("Employment Status", fontsize=10)
            ax2.set_ylabel("Annual Salary (USD)", fontsize=10)
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig2)

    with tab2:
        col_graph1, col_graph2 = st.columns(2)
        
        with col_graph1:
            st.subheader("🔥 Top 10 Highest-Paying Industry Skills")
            top_salary_skills = df_exploded.groupby('skills_list')['salary'].mean().sort_values(ascending=False).head(10)
            
            fig3, ax3 = plt.subplots(figsize=(6, 4.5))
            sns.barplot(x=top_salary_skills.index, y=top_salary_skills.values, ax=ax3, palette='viridis')
            ax3.set_title("Highest Premium Skills (Average Salary)", fontsize=11, fontweight='bold')
            ax3.set_xlabel("Skillset", fontsize=10)
            ax3.set_ylabel("Mean Salary (USD)", fontsize=10)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig3)
            
        with col_graph2:
            st.subheader("🎯 Top 10 Most In-Demand Skills")
            top_demand_skills = df_exploded['skills_list'].value_counts().head(10)
            
            fig4, ax4 = plt.subplots(figsize=(6, 4.5))
            sns.barplot(x=top_demand_skills.index, y=top_demand_skills.values, ax=ax4, palette='magma')
            ax4.set_title("Highest Volume Skills (Job Counts)", fontsize=11, fontweight='bold')
            ax4.set_xlabel("Skillset", fontsize=10)
            ax4.set_ylabel("Total Job Postings Count", fontsize=10)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig4)
            
        st.markdown("---")
        st.subheader("💼 Statistical Core Summary: Popularity vs. Compensation Matrix")
        
        skills_summary = df_exploded.groupby('skills_list').agg(
            Volume_Demand=('skills_list', 'count'),
            Average_Salary_USD=('salary', 'mean')
        ).sort_values('Volume_Demand', ascending=False).head(10)
        
        skills_summary['Average_Salary_USD'] = skills_summary['Average_Salary_USD'].map('${:,.2f}'.format)
        skills_summary.index.name = "Skillset Keyword"
        st.table(skills_summary)

    with tab3:
        st.subheader("👀 Preview: Top 10 Cleaned Records")
        sample_data = df_filtered[['job_title', 'seniority_level', 'status', 'company', 'salary']].head(10).copy()
        sample_data['salary'] = sample_data['salary'].map('${:,.2f}'.format)
        sample_data.columns = ['Job Title', 'Seniority Level', 'Employment Status', 'Company Name', 'Calculated Salary (USD)']
        st.table(sample_data)

except Exception as e:
    st.error(f"Critical error triggered during runtime pipeline execution: {e}")
