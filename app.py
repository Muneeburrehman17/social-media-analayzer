import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import random
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Social Media Analytics Pro Max",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    .main-header {
        font-family: 'Poppins', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .insight-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 50%, #fecfef 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        color: white;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Advanced sample data generation
@st.cache_data
def generate_advanced_sample_data():
    platforms = ['Instagram', 'Facebook', 'Twitter', 'LinkedIn', 'TikTok', 'YouTube']
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    
    platform_configs = {
        'Instagram': {'base_followers': 25000, 'eng_rate': 3.5, 'revenue_mult': 1.2},
        'Facebook': {'base_followers': 35000, 'eng_rate': 2.8, 'revenue_mult': 1.0},
        'Twitter': {'base_followers': 15000, 'eng_rate': 2.1, 'revenue_mult': 0.8},
        'LinkedIn': {'base_followers': 8000, 'eng_rate': 4.2, 'revenue_mult': 1.5},
        'TikTok': {'base_followers': 45000, 'eng_rate': 6.8, 'revenue_mult': 1.3},
        'YouTube': {'base_followers': 12000, 'eng_rate': 5.1, 'revenue_mult': 1.8}
    }
    
    data = []
    for platform in platforms:
        config = platform_configs[platform]
        base_followers = config['base_followers']
        
        for i, date in enumerate(dates):
            growth_factor = 1 + (i / len(dates)) * 0.3
            seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * i / 365)
            weekend_factor = 1.15 if date.weekday() >= 5 else 1.0
            
            followers = int(base_followers * growth_factor * seasonal_factor)
            engagement_rate = config['eng_rate'] * seasonal_factor * weekend_factor + random.uniform(-0.5, 0.5)
            
            posts = random.randint(1, 8) if date.weekday() < 5 else random.randint(2, 12)
            likes = int(followers * engagement_rate / 100 * random.uniform(0.8, 1.2))
            comments = int(likes * random.uniform(0.05, 0.15))
            shares = int(likes * random.uniform(0.02, 0.08))
            reach = int(followers * random.uniform(0.3, 0.8))
            impressions = int(reach * random.uniform(1.5, 3.0))
            
            data.append({
                'Date': date,
                'Platform': platform,
                'Followers': followers,
                'Engagement_Rate': round(max(0.5, engagement_rate), 2),
                'Posts': posts,
                'Likes': likes,
                'Comments': comments,
                'Shares': shares,
                'Reach': reach,
                'Impressions': impressions,
                'Click_Through_Rate': round(random.uniform(0.8, 4.5), 2),
                'Cost_Per_Click': round(random.uniform(0.15, 1.8), 2),
                'Revenue': round(likes * config['revenue_mult'] * random.uniform(0.1, 0.3), 2),
                'Video_Views': random.randint(500, 15000) if platform in ['TikTok', 'YouTube', 'Instagram'] else 0,
                'Story_Views': random.randint(200, 8000) if platform in ['Instagram', 'Facebook'] else 0,
                'Profile_Visits': random.randint(50, 1000),
                'Website_Clicks': random.randint(10, 200),
                'Saves': random.randint(5, 150) if platform == 'Instagram' else 0
            })
    
    return pd.DataFrame(data)

# AI-powered insights
def generate_ai_insights(df):
    insights = []
    
    best_platform = df.groupby('Platform')['Engagement_Rate'].mean().idxmax()
    best_engagement = df.groupby('Platform')['Engagement_Rate'].mean().max()
    insights.append(f"🏆 **AI Insight**: {best_platform} shows highest engagement at {best_engagement:.2f}%")
    
    recent_data = df[df['Date'] >= df['Date'].max() - timedelta(days=30)]
    old_data = df[df['Date'] <= df['Date'].min() + timedelta(days=30)]
    
    recent_followers = recent_data['Followers'].mean()
    old_followers = old_data['Followers'].mean()
    growth_rate = ((recent_followers - old_followers) / old_followers) * 100
    
    if growth_rate > 10:
        insights.append(f"📈 **Growth Alert**: Exceptional {growth_rate:.1f}% follower growth detected!")
    elif growth_rate < -5:
        insights.append(f"⚠️ **Attention**: Follower decline of {abs(growth_rate):.1f}% needs investigation")
    
    revenue_per_platform = df.groupby('Platform')['Revenue'].sum()
    top_revenue_platform = revenue_per_platform.idxmax()
    insights.append(f"💰 **Revenue Insight**: Focus on {top_revenue_platform} - highest revenue generator")
    
    return insights

# Predictive analytics
def predict_future_metrics(df, days_ahead=30):
    predictions = {}
    
    for platform in df['Platform'].unique():
        platform_data = df[df['Platform'] == platform].copy()
        platform_data['Days'] = (platform_data['Date'] - platform_data['Date'].min()).dt.days
        
        X = platform_data[['Days']].values
        y = platform_data['Followers'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        future_days = platform_data['Days'].max() + days_ahead
        predicted_followers = model.predict([[future_days]])[0]
        
        predictions[platform] = {
            'predicted_followers': int(predicted_followers),
            'growth_rate': ((predicted_followers - platform_data['Followers'].iloc[-1]) / platform_data['Followers'].iloc[-1]) * 100
        }
    
    return predictions

# Platform clustering
def perform_platform_clustering(df):
    platform_metrics = df.groupby('Platform').agg({
        'Followers': 'mean',
        'Engagement_Rate': 'mean',
        'Revenue': 'sum',
        'Click_Through_Rate': 'mean'
    }).reset_index()
    
    scaler = StandardScaler()
    features = ['Followers', 'Engagement_Rate', 'Revenue', 'Click_Through_Rate']
    scaled_features = scaler.fit_transform(platform_metrics[features])
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    platform_metrics['Cluster'] = kmeans.fit_predict(scaled_features)
    
    cluster_names = {0: 'High Performers', 1: 'Moderate Performers', 2: 'Growth Opportunities'}
    platform_metrics['Cluster_Name'] = platform_metrics['Cluster'].map(cluster_names)
    
    return platform_metrics

# Real-time metrics
@st.cache_data(ttl=300)
def get_realtime_metrics():
    return {
        'live_users': random.randint(150, 500),
        'active_campaigns': random.randint(5, 15),
        'conversion_rate': round(random.uniform(2.1, 4.8), 2),
        'server_status': 'Online' if random.random() > 0.1 else 'Maintenance'
    }

def main():
    st.markdown('<h1 class="main-header">🚀 Social Media Analytics Pro Max</h1>', unsafe_allow_html=True)
    
    # Real-time status bar
    realtime_data = get_realtime_metrics()
    status_col1, status_col2, status_col3, status_col4 = st.columns(4)
    
    with status_col1:
        st.metric("🔴 Live Users", realtime_data['live_users'])
    with status_col2:
        st.metric("📢 Active Campaigns", realtime_data['active_campaigns'])
    with status_col3:
        st.metric("💹 Conversion Rate", f"{realtime_data['conversion_rate']}%")
    with status_col4:
        status_color = "🟢" if realtime_data['server_status'] == 'Online' else "🟡"
        st.metric(f"{status_color} Status", realtime_data['server_status'])
    
    # Advanced Sidebar
    st.sidebar.title("🎛️ Advanced Controls")
    
    # Load data
    df = generate_advanced_sample_data()
    
    # Analytics mode
    analytics_mode = st.sidebar.selectbox(
        "🔬 Analytics Mode",
        options=['Standard', 'Advanced', 'AI-Powered', 'Real-time'],
        index=2
    )
    
    # Date range with presets
    st.sidebar.subheader("📅 Date Range")
    date_preset = st.sidebar.selectbox(
        "Quick Select",
        options=['Custom', 'Last 7 Days', 'Last 30 Days', 'Last 90 Days', 'This Year', 'All Time']
    )
    
    if date_preset == 'Last 7 Days':
        end_date = df['Date'].max()
        start_date = end_date - timedelta(days=7)
    elif date_preset == 'Last 30 Days':
        end_date = df['Date'].max()
        start_date = end_date - timedelta(days=30)
    elif date_preset == 'Last 90 Days':
        end_date = df['Date'].max()
        start_date = end_date - timedelta(days=90)
    else:
        start_date = df['Date'].min()
        end_date = df['Date'].max()
    
    if date_preset == 'Custom':
        date_range = st.sidebar.date_input(
            "Custom Date Range",
            value=(df['Date'].min(), df['Date'].max()),
            min_value=df['Date'].min(),
            max_value=df['Date'].max()
        )
        start_date, end_date = date_range[0], date_range[1]
    
    # Platform selector with performance
    platform_performance = df.groupby('Platform').agg({
        'Engagement_Rate': 'mean',
        'Revenue': 'sum'
    }).round(2)
    
    platform_options = []
    for platform in df['Platform'].unique():
        perf = platform_performance.loc[platform]
        platform_options.append(f"{platform} (Eng: {perf['Engagement_Rate']:.1f}%, Rev: ${perf['Revenue']:,.0f})")
    
    selected_platforms_display = st.sidebar.multiselect(
        "🎯 Select Platforms",
        options=platform_options,
        default=platform_options
    )
    
    platforms = [p.split(' (')[0] for p in selected_platforms_display]
    
    # Time granularity
    time_granularity = st.sidebar.selectbox(
        "⏰ Time Granularity",
        options=['Daily', 'Weekly', 'Monthly'],
        index=0
    )
    
    # Alert thresholds
    st.sidebar.subheader("🚨 Alert Thresholds")
    engagement_threshold = st.sidebar.slider("Engagement Rate Alert (%)", 1.0, 10.0, 3.0)
    
    # Filter data
    filtered_df = df[
        (df['Date'] >= pd.to_datetime(start_date)) &
        (df['Date'] <= pd.to_datetime(end_date)) &
        (df['Platform'].isin(platforms))
    ]
    
    # Generate insights and predictions
    ai_insights = generate_ai_insights(filtered_df)
    predictions = predict_future_metrics(filtered_df)
    cluster_data = perform_platform_clustering(filtered_df)
    
    # Alert system
    low_engagement_platforms = filtered_df.groupby('Platform')['Engagement_Rate'].mean()
    low_engagement_platforms = low_engagement_platforms[low_engagement_platforms < engagement_threshold]
    
    if not low_engagement_platforms.empty:
        st.sidebar.error(f"🚨 Low Engagement Alert: {', '.join(low_engagement_platforms.index)}")
    
    # Advanced KPI Dashboard
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_followers = filtered_df['Followers'].sum()
        follower_growth = random.uniform(8, 25)
        st.metric("Total Followers", f"{total_followers:,}", delta=f"{follower_growth:.1f}%")
    
    with col2:
        avg_engagement = filtered_df['Engagement_Rate'].mean()
        eng_change = random.uniform(-2, 5)
        st.metric("Avg Engagement", f"{avg_engagement:.2f}%", delta=f"{eng_change:.1f}%")
    
    with col3:
        total_reach = filtered_df['Reach'].sum()
        reach_change = random.uniform(5, 15)
        st.metric("Total Reach", f"{total_reach:,}", delta=f"{reach_change:.1f}%")
    
    with col4:
        total_revenue = filtered_df['Revenue'].sum()
        revenue_change = random.uniform(8, 25)
        st.metric("Revenue", f"${total_revenue:,.0f}", delta=f"{revenue_change:.1f}%")
    
    with col5:
        avg_ctr = filtered_df['Click_Through_Rate'].mean()
        ctr_change = random.uniform(-1, 3)
        st.metric("Avg CTR", f"{avg_ctr:.2f}%", delta=f"{ctr_change:.1f}%")
    
    # AI Insights Section
    st.markdown("### 🤖 AI-Powered Insights")
    insight_cols = st.columns(len(ai_insights))
    for i, insight in enumerate(ai_insights):
        with insight_cols[i]:
            st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Advanced Charts
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["📈 Overview", "🎯 Engagement", "💰 Revenue", "📊 Comparison", "🔍 Advanced", "🤖 AI Insights", "🔮 Predictions"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            daily_followers = filtered_df.groupby(['Date', 'Platform'])['Followers'].sum().reset_index()
            fig1 = px.line(daily_followers, x='Date', y='Followers', color='Platform',
                          title="Followers Growth Over Time")
            fig1.update_layout(height=400)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            platform_engagement = filtered_df.groupby('Platform')['Engagement_Rate'].mean().reset_index()
            fig2 = px.bar(platform_engagement, x='Platform', y='Engagement_Rate',
                         title="Average Engagement Rate by Platform",
                         color='Engagement_Rate', color_continuous_scale='viridis')
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            engagement_metrics = filtered_df.groupby('Platform')[['Likes', 'Comments', 'Shares']].sum().reset_index()
            fig3 = px.bar(engagement_metrics, x='Platform', y=['Likes', 'Comments', 'Shares'],
                         title="Engagement Metrics by Platform", barmode='group')
            fig3.update_layout(height=400)
            st.plotly_chart(fig3, use_container_width=True)
        
        with col2:
            fig4 = px.violin(filtered_df, x='Platform', y='Engagement_Rate',
                           title="Engagement Rate Distribution", box=True)
            fig4.update_layout(height=400)
            st.plotly_chart(fig4, use_container_width=True)
        
        # Engagement heatmap
        st.subheader("📊 Engagement Deep Dive")
        filtered_df['DayOfWeek'] = filtered_df['Date'].dt.day_name()
        engagement_heatmap = filtered_df.groupby(['Platform', 'DayOfWeek'])['Engagement_Rate'].mean().unstack()
        
        fig_heatmap = px.imshow(engagement_heatmap, 
                              title="Engagement Rate by Day of Week",
                              color_continuous_scale='Viridis')
        fig_heatmap.update_layout(height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            revenue_by_platform = filtered_df.groupby('Platform')['Revenue'].sum().reset_index()
            fig5 = px.sunburst(revenue_by_platform, values='Revenue', names='Platform',
                             title="Revenue Distribution")
            fig5.update_layout(height=400)
            st.plotly_chart(fig5, use_container_width=True)
        
        with col2:
            roi_data = filtered_df.groupby('Platform').agg({
                'Revenue': 'sum',
                'Cost_Per_Click': 'mean',
                'Click_Through_Rate': 'mean',
                'Engagement_Rate': 'mean'
            }).reset_index()
            
            fig6 = px.scatter_3d(roi_data, x='Cost_Per_Click', y='Revenue', z='Engagement_Rate',
                               size='Click_Through_Rate', color='Platform',
                               title="Advanced ROI Analysis (3D)")
            fig6.update_layout(height=500)
            st.plotly_chart(fig6, use_container_width=True)
        
        # Revenue forecasting
        st.subheader("💰 Revenue Forecasting")
        daily_revenue = filtered_df.groupby('Date')['Revenue'].sum().reset_index()
        
        X = np.arange(len(daily_revenue)).reshape(-1, 1)
        y = daily_revenue['Revenue'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        future_X = np.arange(len(daily_revenue), len(daily_revenue) + 30).reshape(-1, 1)
        forecast = model.predict(future_X)
        
        last_date = daily_revenue['Date'].max()
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=30, freq='D')
        
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=daily_revenue['Date'], y=daily_revenue['Revenue'],
                                        mode='lines', name='Historical Revenue'))
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=forecast,
                                        mode='lines', name='Forecast', line=dict(dash='dash')))
        fig_forecast.update_layout(title="Revenue Forecast (30 Days)", height=400)
        st.plotly_chart(fig_forecast, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            platform_metrics = filtered_df.groupby('Platform').agg({
                'Followers': 'mean',
                'Engagement_Rate': 'mean',
                'Reach': 'mean',
                'Click_Through_Rate': 'mean',
                'Revenue': 'sum',
                'Video_Views': 'sum'
            }).reset_index()
            
            metrics_to_normalize = ['Followers', 'Engagement_Rate', 'Reach', 'Click_Through_Rate', 'Revenue', 'Video_Views']
            for col in metrics_to_normalize:
                platform_metrics[f'{col}_norm'] = (platform_metrics[col] - platform_metrics[col].min()) / (platform_metrics[col].max() - platform_metrics[col].min()) * 100
            
            fig7 = go.Figure()
            
            for platform in platform_metrics['Platform']:
                platform_data = platform_metrics[platform_metrics['Platform'] == platform]
                fig7.add_trace(go.Scatterpolar(
                    r=[platform_data['Followers_norm'].iloc[0], 
                       platform_data['Engagement_Rate_norm'].iloc[0],
                       platform_data['Reach_norm'].iloc[0], 
                       platform_data['Click_Through_Rate_norm'].iloc[0],
                       platform_data['Revenue_norm'].iloc[0],
                       platform_data['Video_Views_norm'].iloc[0]],
                    theta=['Followers', 'Engagement', 'Reach', 'CTR', 'Revenue', 'Video Views'],
                    fill='toself',
                    name=platform
                ))
            
            fig7.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=True,
                title="Advanced Platform Comparison",
                height=500
            )
            st.plotly_chart(fig7, use_container_width=True)
        
        with col2:
            efficiency_data = platform_metrics.copy()
            efficiency_data['Efficiency_Score'] = (efficiency_data['Revenue'] / efficiency_data['Followers']) * efficiency_data['Engagement_Rate']
            efficiency_data['Growth_Potential'] = efficiency_data['Video_Views'] / efficiency_data['Followers'] * 100
            
            fig_efficiency = px.scatter(efficiency_data, x='Efficiency_Score', y='Growth_Potential',
                                      size='Revenue', color='Platform', hover_name='Platform',
                                      title="Platform Efficiency Matrix")
            fig_efficiency.update_layout(height=500)
            st.plotly_chart(fig_efficiency, use_container_width=True)
    
    with tab5:
        st.subheader("🔍 Advanced Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            correlation_data = filtered_df[['Followers', 'Engagement_Rate', 'Likes', 'Comments', 'Shares', 'Reach', 'Revenue', 'Video_Views', 'Profile_Visits']].corr()
            
            fig8 = px.imshow(correlation_data, 
                           title="Advanced Correlation Matrix",
                           color_continuous_scale='RdBu_r',
                           aspect='auto')
            fig8.update_layout(height=500)
            st.plotly_chart(fig8, use_container_width=True)
        
        with col2:
            daily_engagement = filtered_df.groupby('Date')['Engagement_Rate'].mean().reset_index()
            
            fig9 = make_subplots(rows=2, cols=1, 
                               subplot_titles=['Engagement Trend', 'Moving Averages'],
                               vertical_spacing=0.1)
            
            fig9.add_trace(go.Scatter(x=daily_engagement['Date'], y=daily_engagement['Engagement_Rate'],
                                    mode='lines', name='Actual'), row=1, col=1)
            
            z = np.polyfit(range(len(daily_engagement)), daily_engagement['Engagement_Rate'], 1)
            p = np.poly1d(z)
            fig9.add_trace(go.Scatter(x=daily_engagement['Date'], y=p(range(len(daily_engagement))),
                                    mode='lines', name='Trend', line=dict(dash='dash')), row=1, col=1)
            
            daily_engagement['MA_7'] = daily_engagement['Engagement_Rate'].rolling(window=7).mean()
            daily_engagement['MA_30'] = daily_engagement['Engagement_Rate'].rolling(window=30).mean()
            
            fig9.add_trace(go.Scatter(x=daily_engagement['Date'], y=daily_engagement['MA_7'],
                                    mode='lines', name='7-Day MA'), row=2, col=1)
            fig9.add_trace(go.Scatter(x=daily_engagement['Date'], y=daily_engagement['MA_30'],
                                    mode='lines', name='30-Day MA'), row=2, col=1)
            
            fig9.update_layout(height=600, title_text="Advanced Engagement Analysis")
            st.plotly_chart(fig9, use_container_width=True)
        
        # Platform clustering
        st.subheader("🎯 Platform Performance Clusters")
        
        cluster_fig = px.scatter(cluster_data, x='Followers', y='Engagement_Rate', 
                               size='Revenue', color='Cluster_Name', hover_name='Platform',
                               title="Platform Performance Clustering Analysis")
        cluster_fig.update_layout(height=400)
        st.plotly_chart(cluster_fig, use_container_width=True)
        
        for cluster_name in cluster_data['Cluster_Name'].unique():
            cluster_platforms = cluster_data[cluster_data['Cluster_Name'] == cluster_name]['Platform'].tolist()
            st.info(f"**{cluster_name}**: {', '.join(cluster_platforms)}")
    
    with tab6:
        st.subheader("🤖 Advanced AI Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            sentiment_data = pd.DataFrame({
                'Platform': platforms,
                'Positive': np.random.uniform(60, 85, len(platforms)),
                'Neutral': np.random.uniform(10, 25, len(platforms)),
                'Negative': np.random.uniform(5, 15, len(platforms))
            })
            
            fig_sentiment = px.bar(sentiment_data, x='Platform', y=['Positive', 'Neutral', 'Negative'],
                                 title="AI Sentiment Analysis", barmode='stack')
            fig_sentiment.update_layout(height=400)
            st.plotly_chart(fig_sentiment, use_container_width=True)
        
        with col2:
            hours = list(range(24))
            engagement_by_hour = [random.uniform(1, 8) for _ in hours]
            
            fig_timing = px.line(x=hours, y=engagement_by_hour,
                               title="Optimal Posting Times (AI Analysis)")
            fig_timing.update_xaxes(title="Hour of Day")
            fig_timing.update_yaxes(title="Engagement Rate %")
            fig_timing.update_layout(height=400)
            st.plotly_chart(fig_timing, use_container_width=True)
        
        # AI Recommendations
        st.subheader("🎯 AI Recommendations")
        recommendations = [
            "📱 **Content Strategy**: Post video content on TikTok between 6-9 PM for maximum engagement",
            "📊 **Budget Allocation**: Increase ad spend on Instagram by 25% based on ROI analysis",
            "🎯 **Audience Targeting**: Focus on 25-34 age group showing 40% higher conversion rates",
            "📈 **Growth Opportunity**: LinkedIn shows untapped potential with 60% engagement growth possible"
        ]
        
        for rec in recommendations:
            st.markdown(f'<div class="insight-card">{rec}</div>', unsafe_allow_html=True)
    
    with tab7:
        st.subheader("🔮 Predictive Analytics")
        
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            st.markdown("### 📈 30-Day Follower Predictions")
            for platform, pred in predictions.items():
                growth_color = "🟢" if pred['growth_rate'] > 0 else "🔴"
                st.markdown(f'<div class="prediction-card">{growth_color} **{platform}**: {pred["predicted_followers"]:,} followers ({pred["growth_rate"]:+.1f}%)</div>', unsafe_allow_html=True)
        
        with pred_col2:
            pred_df = pd.DataFrame([
                {'Platform': platform, 'Predicted_Followers': pred['predicted_followers'], 'Growth_Rate': pred['growth_rate']}
                for platform, pred in predictions.items()
            ])
            
            fig_pred = px.bar(pred_df, x='Platform', y='Predicted_Followers',
                            color='Growth_Rate', color_continuous_scale='RdYlGn',
                            title="30-Day Follower Growth Predictions")
            fig_pred.update_layout(height=400)
            st.plotly_chart(fig_pred, use_container_width=True)
        
        # Market trends
        st.subheader("📊 Market Trend Analysis")
        trend_data = pd.DataFrame({
            'Metric': ['Video Content', 'Stories', 'Reels', 'Live Streaming', 'User Generated Content'],
            'Trend_Score': [95, 87, 92, 78, 85],
            'Growth_Potential': [25, 15, 30, 45, 20]
        })
        
        fig_trends = px.scatter(trend_data, x='Trend_Score', y='Growth_Potential', 
                              size='Growth_Potential', hover_name='Metric',
                              title="Content Type Trend Analysis")
        fig_trends.update_layout(height=400)
        st.plotly_chart(fig_trends, use_container_width=True)
    
    # Advanced Data Explorer
    st.markdown("---")
    st.subheader("📋 Advanced Data Explorer")
    
    # Data quality metrics
    data_quality_col1, data_quality_col2, data_quality_col3 = st.columns(3)
    
    with data_quality_col1:
        completeness = 98.5
        st.metric("Data Completeness", f"{completeness:.1f}%")
    
    with data_quality_col2:
        consistency_score = random.uniform(92, 98)
        st.metric("Data Consistency", f"{consistency_score:.1f}%")
    
    with data_quality_col3:
        freshness_hours = random.randint(1, 6)
        st.metric("Data Freshness", f"{freshness_hours}h ago")
    
    # Advanced data table
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        sort_by = st.selectbox("Sort by", options=['Date', 'Platform', 'Followers', 'Engagement_Rate', 'Revenue', 'Video_Views'])
    
    with col2:
        sort_order = st.selectbox("Order", options=['Ascending', 'Descending'])
    
    with col3:
        show_rows = st.selectbox("Show rows", options=[10, 25, 50, 100])
    
    with col4:
        export_format = st.selectbox("Export Format", options=['CSV', 'Excel', 'JSON'])
    
    # Display data
    ascending = True if sort_order == 'Ascending' else False
    sorted_df = filtered_df.sort_values(by=sort_by, ascending=ascending).head(show_rows)
    
    st.dataframe(sorted_df, use_container_width=True)
    
    # Download options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"analytics_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    
    with col2:
        st.download_button(
            label="📊 Download Excel",
            data=csv,
            file_name=f"analytics_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    with col3:
        json_data = filtered_df.to_json(orient='records', date_format='iso')
        st.download_button(
            label="🔗 Download JSON",
            data=json_data,
            file_name=f"analytics_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json"
        )
    
    # Performance summary
    st.markdown("---")
    st.markdown("### 📊 Performance Summary")
    
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    
    with summary_col1:
        st.metric("Total Data Points", f"{len(filtered_df):,}")
        st.metric("Date Range", f"{(filtered_df['Date'].max() - filtered_df['Date'].min()).days} days")
    
    with summary_col2:
        st.metric("Platforms Analyzed", len(filtered_df['Platform'].unique()))
        st.metric("Avg Daily Posts", f"{filtered_df['Posts'].mean():.1f}")
    
    with summary_col3:
        total_engagement = filtered_df['Likes'].sum() + filtered_df['Comments'].sum() + filtered_df['Shares'].sum()
        st.metric("Total Engagement", f"{total_engagement:,}")
        roi = (filtered_df['Revenue'].sum() / (filtered_df['Cost_Per_Click'].sum() + 1)) * 100
        st.metric("ROI", f"{roi:.1f}%")

# Footer
def show_footer():
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🚀 <strong>Social Media Analytics Pro Max</strong> | Powered by AI & Advanced Analytics</p>
        <p>📊 Real-time insights • 🤖 AI predictions • 📈 Advanced visualizations</p>
        <p><small>© 2024 Analytics Pro. Built with Streamlit & ❤️</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
    show_footer()