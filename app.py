import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import warnings
import pickle
import io
import base64
from datetime import datetime
import plotly.figure_factory as ff

# Configure page
st.set_page_config(
    page_title="Global Trade Analytics Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff6b6b;
        margin: 1rem 0;
    }
    
    .success-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #4ecdc4;
        margin: 1rem 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0px 0px;
        padding: 10px 16px;
        color: #262730;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
    }
    
    .stSelectbox {
        background-color: transparent;
    }
    
    .stSelectbox > div > div {
        background-color: #2C2F33 !important;
        color: white !important;
    }
    
    .stSelectbox > div > div > div {
        background-color: #2C2F33 !important;
        color: white !important;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)

# Suppress warnings
warnings.filterwarnings('ignore')

@st.cache_data
def load_data():
    """Load and preprocess the data"""
    try:
        df = pd.read_csv('export.csv')
        
        # Convert Year to datetime for better handling
        df['Year'] = pd.to_datetime(df['Year'], format='%Y')
        
        # Handle missing values
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        
        # Create additional features
        df['Trade_Balance'] = df['Export (US$ Thousand)'] - df['Import (US$ Thousand)']
        df['Trade_Ratio'] = df['Export (US$ Thousand)'] / (df['Import (US$ Thousand)'] + 1e-8)
        df['Total_Trade'] = df['Export (US$ Thousand)'] + df['Import (US$ Thousand)']
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def create_download_link(df, filename, text):
    """Create a download link for the dataframe"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🌍 Global Trade Analytics Dashboard</h1>
        <p>Comprehensive Analysis of International Trade Data (1988-2021)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check if 'export.csv' exists in the current directory.")
        return
    
    # Sidebar for filters
    st.sidebar.markdown("### 📊 Data Filters")
    
    # Year filter
    years = sorted(df['Year'].dt.year.unique())
    all_years_option = ["All Years"] + years
    
    selected_years_input = st.sidebar.multiselect(
        "Select Years:",
        all_years_option,
        default=["All Years"]
    )
    
    # Handle "All Years" selection
    if "All Years" in selected_years_input:
        selected_years = years
    else:
        selected_years = [year for year in selected_years_input if year != "All Years"]
    
    # Country filter
    countries = sorted(df['Partner Name'].unique())
    all_countries_option = ["All Countries"] + countries
    
    selected_countries_input = st.sidebar.multiselect(
        "Select Countries:",
        all_countries_option,
        default=["All Countries"]
    )
    
    # Handle "All Countries" selection
    if "All Countries" in selected_countries_input:
        selected_countries = countries
    else:
        selected_countries = [country for country in selected_countries_input if country != "All Countries"]
    
    # Apply filters
    if selected_years:
        df_filtered = df[df['Year'].dt.year.isin(selected_years)]
    else:
        df_filtered = df
    
    if selected_countries:
        df_filtered = df_filtered[df_filtered['Partner Name'].isin(selected_countries)]
    
    # Main content with tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📈 Data Overview", 
        "📊 Data Visualizations", 
        "🔍 EDA", 
        "📋 Statistical Analysis",
        "🤖 Model Application",
        "🧠 Model Interpretation",
        "💾 Export Section"
    ])
    
    # Tab 1: Data Overview
    with tab1:
        st.markdown("## 📈 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📊 Total Records</h3>
                <h2>{len(df_filtered):,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🌍 Countries</h3>
                <h2>{df_filtered['Partner Name'].nunique():,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📅 Years</h3>
                <h2>{df_filtered['Year'].dt.year.nunique():,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📈 Features</h3>
                <h2>{len(df_filtered.columns):,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Data info
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📋 Dataset Information")
            st.dataframe(df_filtered.head(10), use_container_width=True)
        
        with col2:
            st.subheader("📊 Data Types")
            dtype_df = pd.DataFrame({
                'Column': df_filtered.columns,
                'Type': df_filtered.dtypes.astype(str),
                'Non-Null Count': df_filtered.count(),
                'Null Count': df_filtered.isnull().sum()
            })
            st.dataframe(dtype_df, use_container_width=True)
        
        # Summary statistics
        st.subheader("📈 Summary Statistics")
        st.dataframe(df_filtered.describe(), use_container_width=True)
    
    # Tab 2: Data Visualizations
    with tab2:
        st.markdown("## 📊 Data Visualizations")
        
        # Time series of global trade
        st.subheader("🌍 Global Trade Trends Over Time")
        
        yearly_trade = df_filtered.groupby('Year').agg({
            'Export (US$ Thousand)': 'sum',
            'Import (US$ Thousand)': 'sum',
            'Total_Trade': 'sum'
        }).reset_index()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=yearly_trade['Year'], 
            y=yearly_trade['Export (US$ Thousand)'],
            mode='lines+markers',
            name='Exports',
            line=dict(color='#667eea', width=3)
        ))
        fig.add_trace(go.Scatter(
            x=yearly_trade['Year'], 
            y=yearly_trade['Import (US$ Thousand)'],
            mode='lines+markers',
            name='Imports',
            line=dict(color='#764ba2', width=3)
        ))
        
        fig.update_layout(
            title="Global Trade Volume Over Time",
            xaxis_title="Year",
            yaxis_title="Trade Volume (US$ Thousand)",
            template="plotly_white",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Top countries by trade volume
        st.subheader("🏆 Top Countries by Trade Volume")
        
        top_countries = df_filtered.groupby('Partner Name').agg({
            'Total_Trade': 'sum'
        }).sort_values('Total_Trade', ascending=False).head(15)
        
        fig = px.bar(
            top_countries.reset_index(),
            x='Partner Name',
            y='Total_Trade',
            title="Top 15 Countries by Total Trade Volume",
            color='Total_Trade',
            color_continuous_scale='viridis'
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            template="plotly_white",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Trade balance distribution
        st.subheader("💰 Trade Balance Distribution")
        
        fig = px.histogram(
            df_filtered,
            x='Trade_Balance',
            nbins=50,
            title="Distribution of Trade Balance",
            color_discrete_sequence=['#667eea']
        )
        fig.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("🔗 Correlation Matrix")
        
        numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
        correlation_matrix = df_filtered[numeric_cols].corr()
        
        fig = px.imshow(
            correlation_matrix,
            title="Correlation Matrix of Numeric Features",
            color_continuous_scale='RdBu',
            aspect="auto"
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: EDA
    with tab3:
        st.markdown("## 🔍 Exploratory Data Analysis")
        
        # Geographic analysis
        st.subheader("🌍 Geographic Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Export vs Import scatter
            fig = px.scatter(
                df_filtered,
                x='Export (US$ Thousand)',
                y='Import (US$ Thousand)',
                size='Total_Trade',
                color='Partner Name',
                title="Export vs Import Relationship",
                hover_data=['Partner Name', 'Year']
            )
            fig.update_layout(template="plotly_white", height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Trade ratio analysis
            fig = px.box(
                df_filtered,
                y='Trade_Ratio',
                title="Trade Ratio Distribution",
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(template="plotly_white", height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Time series analysis
        st.subheader("⏰ Time Series Analysis")
        
        # Yearly growth rates
        yearly_growth = df_filtered.groupby(['Year', 'Partner Name']).agg({
            'Export (US$ Thousand)': 'sum',
            'Import (US$ Thousand)': 'sum'
        }).reset_index()
        
        yearly_growth = yearly_growth.sort_values(['Partner Name', 'Year'])
        yearly_growth['Export_Growth'] = yearly_growth.groupby('Partner Name')['Export (US$ Thousand)'].pct_change() * 100
        yearly_growth['Import_Growth'] = yearly_growth.groupby('Partner Name')['Import (US$ Thousand)'].pct_change() * 100
        
        fig = px.line(
            yearly_growth,
            x='Year',
            y='Export_Growth',
            color='Partner Name',
            title="Export Growth Rates Over Time"
        )
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistical insights
        st.subheader("📊 Statistical Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Average Export Value",
                f"${df_filtered['Export (US$ Thousand)'].mean():,.0f}K"
            )
        
        with col2:
            st.metric(
                "Average Import Value",
                f"${df_filtered['Import (US$ Thousand)'].mean():,.0f}K"
            )
        
        with col3:
            st.metric(
                "Average Trade Balance",
                f"${df_filtered['Trade_Balance'].mean():,.0f}K"
            )
    
    # Tab 4: Statistical Analysis
    with tab4:
        st.markdown("## 📋 Statistical Analysis")
        
        # Statistical tests and analysis
        st.subheader("📊 Descriptive Statistics")
        
        # Detailed statistics by country
        country_stats = df_filtered.groupby('Partner Name').agg({
            'Export (US$ Thousand)': ['mean', 'std', 'min', 'max'],
            'Import (US$ Thousand)': ['mean', 'std', 'min', 'max'],
            'Trade_Balance': ['mean', 'std', 'min', 'max']
        }).round(2)
        
        st.dataframe(country_stats, use_container_width=True)
        
        # Outlier detection
        st.subheader("🔍 Outlier Analysis")
        
        # Box plots for key variables
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Export Values', 'Import Values', 'Trade Balance')
        )
        
        fig.add_trace(
            go.Box(y=df_filtered['Export (US$ Thousand)'], name='Export'),
            row=1, col=1
        )
        fig.add_trace(
            go.Box(y=df_filtered['Import (US$ Thousand)'], name='Import'),
            row=1, col=2
        )
        fig.add_trace(
            go.Box(y=df_filtered['Trade_Balance'], name='Trade Balance'),
            row=1, col=3
        )
        
        fig.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        
        # Distribution analysis
        st.subheader("📈 Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                df_filtered,
                x='Export (US$ Thousand)',
                nbins=50,
                title="Export Value Distribution",
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(
                df_filtered,
                x='Import (US$ Thousand)',
                nbins=50,
                title="Import Value Distribution",
                color_discrete_sequence=['#764ba2']
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    # Tab 5: Model Application
    with tab5:
        st.markdown("## 🤖 Model Application")
        
        # Model selection
        st.subheader("🎯 Select Target Variable")
        
        target_options = ['Export (US$ Thousand)', 'Import (US$ Thousand)', 'Trade_Balance']
        target_variable = st.selectbox("Choose target variable:", target_options)
        
        # Feature selection
        st.subheader("🔧 Feature Engineering")
        
        # Prepare features
        feature_columns = [
            'Import (US$ Thousand)', 'Export Product Share (%)', 'Import Product Share (%)',
            'Revealed comparative advantage', 'World Growth (%)', 'Country Growth (%)',
            'AHS Simple Average (%)', 'AHS Weighted Average (%)', 'AHS Total Tariff Lines',
            'MFN Simple Average (%)', 'MFN Weighted Average (%)', 'MFN Total Tariff Lines'
        ]
        
        # Remove target from features if it's selected
        if target_variable in feature_columns:
            feature_columns.remove(target_variable)
        
        # Check if we have enough data
        if len(df_filtered) < 100:
            st.warning("⚠️ Insufficient data for modeling. Please select more years or countries.")
            return
        
        # Prepare data for modeling
        model_data = df_filtered[feature_columns + [target_variable]].dropna()
        
        if len(model_data) < 50:
            st.warning("⚠️ Insufficient data after removing missing values. Please adjust filters.")
            return
        
        X = model_data[feature_columns]
        y = model_data[target_variable]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Model selection
        st.subheader("🤖 Select Models")
        
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0)
        }
        
        selected_models = st.multiselect(
            "Choose models to compare:",
            list(models.keys()),
            default=['Random Forest', 'Gradient Boosting', 'Linear Regression']
        )
        
        if st.button("🚀 Train Models"):
            if not selected_models:
                st.warning("⚠️ Please select at least one model.")
                return
            
            # Train and evaluate models
            results = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, model_name in enumerate(selected_models):
                status_text.text(f"Training {model_name}...")
                
                model = models[model_name]
                
                # Train model
                if model_name in ['Random Forest', 'Gradient Boosting']:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                else:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                results[model_name] = {
                    'RMSE': rmse,
                    'MAE': mae,
                    'R²': r2,
                    'Predictions': y_pred,
                    'Model': model
                }
                
                progress_bar.progress((i + 1) / len(selected_models))
            
            status_text.text("✅ Training completed!")
            
            # Display results
            st.subheader("📊 Model Performance Comparison")
            
            # Create results dataframe
            results_df = pd.DataFrame({
                'Model': list(results.keys()),
                'RMSE': [results[model]['RMSE'] for model in results.keys()],
                'MAE': [results[model]['MAE'] for model in results.keys()],
                'R²': [results[model]['R²'] for model in results.keys()]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Visualize predictions
            st.subheader("📈 Prediction vs Actual")
            
            fig = go.Figure()
            
            for model_name in results.keys():
                fig.add_trace(go.Scatter(
                    x=y_test,
                    y=results[model_name]['Predictions'],
                    mode='markers',
                    name=model_name,
                    hovertemplate=f'{model_name}<br>Actual: %{{x}}<br>Predicted: %{{y}}<extra></extra>'
                ))
            
            # Add perfect prediction line
            min_val = min(y_test.min(), min([results[model]['Predictions'].min() for model in results.keys()]))
            max_val = max(y_test.max(), max([results[model]['Predictions'].max() for model in results.keys()]))
            
            fig.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            ))
            
            fig.update_layout(
                title="Predicted vs Actual Values",
                xaxis_title="Actual Values",
                yaxis_title="Predicted Values",
                template="plotly_white",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Store results in session state
            st.session_state.model_results = results
            st.session_state.best_model = max(results.keys(), key=lambda x: results[x]['R²'])
            
            st.success(f"✅ Best model: {st.session_state.best_model} (R² = {results[st.session_state.best_model]['R²']:.4f})")
    
    # Tab 6: Model Interpretation
    with tab6:
        st.markdown("## 🧠 Model Interpretation")
        
        if 'model_results' not in st.session_state:
            st.warning("⚠️ Please train models in the Model Application tab first.")
            return
        
        results = st.session_state.model_results
        best_model_name = st.session_state.best_model
        
        st.subheader(f"🎯 Feature Importance - {best_model_name}")
        
        # Get feature importance for tree-based models
        if best_model_name in ['Random Forest', 'Gradient Boosting']:
            best_model = results[best_model_name]['Model']
            
            if hasattr(best_model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'Feature': feature_columns,
                    'Importance': best_model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                fig = px.bar(
                    importance_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title=f"Feature Importance - {best_model_name}",
                    color='Importance',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(template="plotly_white", height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(importance_df, use_container_width=True)
        
        # Model comparison
        st.subheader("📊 Model Comparison")
        
        # Create comparison chart
        fig = go.Figure()
        
        models = list(results.keys())
        metrics = ['RMSE', 'MAE', 'R²']
        
        for metric in metrics:
            values = [results[model][metric] for model in models]
            fig.add_trace(go.Bar(
                name=metric,
                x=models,
                y=values,
                text=[f'{v:.4f}' for v in values],
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Model Performance Comparison",
            barmode='group',
            template="plotly_white",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Residual analysis
        st.subheader("🔍 Residual Analysis")
        
        best_predictions = results[best_model_name]['Predictions']
        
        # Prepare test data for residuals
        residuals = y_test - best_predictions
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(
                x=best_predictions,
                y=residuals,
                title="Residual Plot",
                labels={'x': 'Predicted Values', 'y': 'Residuals'}
            )
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(
                x=residuals,
                title="Residual Distribution",
                nbins=30
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Model insights
        st.subheader("💡 Model Insights")
        
        insights = [
            f"**Best Model**: {best_model_name}",
            f"**R² Score**: {results[best_model_name]['R²']:.4f}",
            f"**RMSE**: {results[best_model_name]['RMSE']:.2f}",
            f"**MAE**: {results[best_model_name]['MAE']:.2f}",
            f"**Training Samples**: {len(X_train)}",
            f"**Test Samples**: {len(X_test)}"
        ]
        
        for insight in insights:
            st.markdown(f"• {insight}")
    
    # Tab 7: Export Section
    with tab7:
        st.markdown("## 💾 Export Section")
        
        st.subheader("📊 Export Data")
        
        # Export filtered data
        st.markdown("### 📋 Filtered Dataset")
        csv_link = create_download_link(df_filtered, "filtered_trade_data.csv", "📥 Download Filtered Data (CSV)")
        st.markdown(csv_link, unsafe_allow_html=True)
        
        # Export model results
        if 'model_results' in st.session_state:
            st.markdown("### 🤖 Model Results")
            
            results = st.session_state.model_results
            
            # Create model results dataframe
            model_results_df = pd.DataFrame({
                'Model': list(results.keys()),
                'RMSE': [results[model]['RMSE'] for model in results.keys()],
                'MAE': [results[model]['MAE'] for model in results.keys()],
                'R²': [results[model]['R²'] for model in results.keys()]
            })
            
            csv_link = create_download_link(model_results_df, "model_results.csv", "📥 Download Model Results (CSV)")
            st.markdown(csv_link, unsafe_allow_html=True)
            
            # Export best model
            st.markdown("### 🏆 Best Model Export")
            
            best_model_name = st.session_state.best_model
            best_model = results[best_model_name]['Model']
            
            # Save model
            model_filename = f"best_model_{best_model_name.lower().replace(' ', '_')}.pkl"
            
            # Create model info
            model_info = {
                'model_name': best_model_name,
                'model': best_model,
                'feature_columns': feature_columns,
                'target_variable': target_variable,
                'performance_metrics': results[best_model_name],
                'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'data_shape': X_train.shape
            }
            
            # Save model
            with open(model_filename, 'wb') as f:
                pickle.dump(model_info, f)
            
            st.success(f"✅ Best model saved as '{model_filename}'")
            
            # Download model
            with open(model_filename, 'rb') as f:
                model_bytes = f.read()
            
            st.download_button(
                label="📥 Download Best Model",
                data=model_bytes,
                file_name=model_filename,
                mime="application/octet-stream"
            )
        
        # Export code
        st.markdown("### 💻 Ready-to-Use Code")
        
        code_snippet = f"""
# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# Load your data
df = pd.read_csv('export.csv')

# Prepare features and target
feature_columns = {feature_columns}
target_variable = '{target_variable}'

# Prepare data
model_data = df[feature_columns + [target_variable]].dropna()
X = model_data[feature_columns]
y = model_data[target_variable]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Load the best model
with open('{model_filename}', 'rb') as f:
    model_info = pickle.load(f)

best_model = model_info['model']

# Make predictions
if '{best_model_name}' in ['Random Forest', 'Gradient Boosting']:
    predictions = best_model.predict(X_test)
else:
    predictions = best_model.predict(X_test_scaled)

print(f"Model: {{model_info['model_name']}}")
print(f"R² Score: {{model_info['performance_metrics']['R²']:.4f}}")
print(f"RMSE: {{model_info['performance_metrics']['RMSE']:.2f}}")
"""
        
        st.code(code_snippet, language='python')
        
        # Copy code button
        st.button("📋 Copy Code", on_click=lambda: st.write("Code copied to clipboard!"))
        
        # Summary report
        st.markdown("### 📄 Summary Report")
        
        report = f"""
# Global Trade Analytics Report

## Dataset Overview
- Total Records: {len(df_filtered):,}
- Countries: {df_filtered['Partner Name'].nunique():,}
- Years: {df_filtered['Year'].dt.year.nunique():,}
- Features: {len(df_filtered.columns):,}

## Analysis Period
- Selected Years: {', '.join(map(str, selected_years)) if selected_years else 'All years'}
- Selected Countries: {len(selected_countries) if selected_countries else 'All countries'}

## Model Performance
"""
        
        if 'model_results' in st.session_state:
            results = st.session_state.model_results
            best_model_name = st.session_state.best_model
            
            report += f"""
- Best Model: {best_model_name}
- R² Score: {results[best_model_name]['R²']:.4f}
- RMSE: {results[best_model_name]['RMSE']:.2f}
- MAE: {results[best_model_name]['MAE']:.2f}

## Key Insights
- The {best_model_name} performed best for predicting {target_variable}
- Model trained on {len(X_train)} samples and tested on {len(X_test)} samples
- Feature importance analysis available for tree-based models
"""
        
        st.text_area("Report", report, height=300)
        
        # Download report
        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="trade_analytics_report.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main() 