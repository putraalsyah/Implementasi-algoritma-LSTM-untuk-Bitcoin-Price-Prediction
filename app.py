from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from datetime import datetime
import io
import base64

app = Flask(__name__)

# Global variables
model = None
scaler = None
last_60_days_data = None

def load_model_and_scaler():
    """Load the trained model and scaler"""
    global model, scaler, last_60_days_data
    
    try:
        # Load model
        if os.path.exists('bitcoin_lstm_model.h5'):
            model = load_model('bitcoin_lstm_model.h5')
            print("✓ Model loaded successfully")
        else:
            print("⚠ Model file not found. Please train the model first.")
            
        # Load scaler
        if os.path.exists('scaler.pkl'):
            scaler = joblib.load('scaler.pkl')
            print("✓ Scaler loaded successfully")
        else:
            print("⚠ Scaler file not found. Please save the scaler first.")
            
        # Load last 60 days data for prediction
        if os.path.exists('last_60_days.npy'):
            last_60_days_data = np.load('last_60_days.npy')
            print("✓ Last 60 days data loaded successfully")
        else:
            print("⚠ Last 60 days data not found. Using dummy data.")
            # Create dummy data if file doesn't exist
            last_60_days_data = np.random.uniform(20000, 120000, 60).reshape(-1, 1)
            
    except Exception as e:
        print(f"Error loading model/scaler: {str(e)}")

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get current price from request
        data = request.get_json()
        current_price = float(data.get('current_price', 0))
        
        if current_price <= 0:
            return jsonify({
                'success': False,
                'message': 'Invalid price value'
            })
        
        # Check if model and scaler are loaded
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'message': 'Model or scaler not loaded. Please ensure model files exist.'
            })
        
        # Prepare data for prediction
        # Update the last value in our sequence with current price
        prediction_data = last_60_days_data.copy()
        prediction_data[-1] = current_price
        
        # Scale the data
        scaled_data = scaler.transform(prediction_data)
        
        # Reshape for LSTM input (1, 60, 1)
        X_pred = np.reshape(scaled_data, (1, 60, 1))
        
        # Make prediction
        predicted_scaled = model.predict(X_pred, verbose=0)
        
        # Inverse transform to get actual price
        predicted_price = scaler.inverse_transform(predicted_scaled)[0][0]
        
        # Convert numpy types to Python native types for JSON serialization
        predicted_price = float(predicted_price)
        current_price = float(current_price)
        
        # Calculate price change
        price_change = predicted_price - current_price
        price_change_percent = (price_change / current_price) * 100
        
        # Generate visualization
        chart_url = generate_prediction_chart(current_price, predicted_price)
        
        return jsonify({
            'success': True,
            'current_price': round(float(current_price), 2),
            'predicted_price': round(float(predicted_price), 2),
            'price_change': round(float(price_change), 2),
            'price_change_percent': round(float(price_change_percent), 2),
            'chart_url': chart_url
        })
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'Prediction error: {str(e)}'
        })

def generate_prediction_chart(current_price, predicted_price):
    """Generate a simple chart showing prediction"""
    try:
        plt.figure(figsize=(10, 6))
        
        # Create simple visualization
        days = ['Hari Ini', 'Prediksi Besok']
        prices = [current_price, predicted_price]
        colors = ['#667eea', '#764ba2']
        
        bars = plt.bar(days, prices, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar, price in zip(bars, prices):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'${price:,.2f}',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.title('Prediksi Harga Bitcoin', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('Harga (USD)', fontsize=12)
        plt.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add change indicator
        change = predicted_price - current_price
        change_percent = (change / current_price) * 100
        change_text = f"Perubahan: ${change:+,.2f} ({change_percent:+.2f}%)"
        change_color = 'green' if change >= 0 else 'red'
        plt.text(0.5, 0.95, change_text, 
                transform=plt.gca().transAxes,
                fontsize=11, fontweight='bold',
                color=change_color,
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Save to static folder
        if not os.path.exists('static'):
            os.makedirs('static')
        
        chart_path = 'static/prediction_plot.png'
        plt.savefig(chart_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        return '/static/prediction_plot.png'
        
    except Exception as e:
        print(f"Chart generation error: {str(e)}")
        return None

@app.route('/model-info')
def model_info():
    """Return model information"""
    if model is None:
        return jsonify({
            'loaded': False,
            'message': 'Model not loaded'
        })
    
    try:
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        
        return jsonify({
            'loaded': True,
            'architecture': '\n'.join(model_summary),
            'total_params': model.count_params()
        })
    except Exception as e:
        return jsonify({
            'loaded': False,
            'message': str(e)
        })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'timestamp': datetime.now().isoformat()
    })

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("="*70)
    print("Bitcoin LSTM Price Prediction Web Application")
    print("="*70)
    
    # Load model and scaler on startup
    load_model_and_scaler()
    
    # Create necessary directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("\n📊 Server Information:")
    print(f"   Model loaded: {model is not None}")
    print(f"   Scaler loaded: {scaler is not None}")
    print(f"   Data loaded: {last_60_days_data is not None}")
    print("\n🚀 Starting Flask server...")
    print("   Access the app at: http://localhost:5000")
    print("="*70 + "\n")
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)