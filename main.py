# main.py - WITH ERROR HANDLING
import sys
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.data_processing import DataProcessor
    from src.model_training import ModelTrainer
    from src.predictor import RiskPredictor
    print("✅ All modules imported successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

class SocialMediaAddictionAnalysis:
    def __init__(self):
        self.df = None
        
    def load_local_dataset(self):
        """Load dataset from local CSV file"""
        possible_files = [
            'social_media_dataset.csv',
            'social_media_addiction.csv', 
            'dataset.csv',
            'data.csv'
        ]
        
        for file_name in possible_files:
            if os.path.exists(file_name):
                try:
                    self.df = pd.read_csv(file_name)
                    print(f"✅ Dataset loaded successfully from: {file_name}")
                    print(f"Dataset shape: {self.df.shape}")
                    return
                except Exception as e:
                    print(f"❌ Error reading {file_name}: {e}")
                    continue
        
        # If no CSV file found, create one
        print("❌ No local dataset found. Creating dataset...")
        self.create_screen_time_dataset()
    
    def create_screen_time_dataset(self):
        """Create dataset focused on screen time and addiction risk"""
        print("Creating social media addiction dataset...")
        np.random.seed(42)
        n_samples = 800
        
        data = {
            'screen_time_hours': np.round(np.random.exponential(3, n_samples) + 0.5, 1),
            'age': np.random.randint(16, 45, n_samples),
            'gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.48, 0.52]),
            'sleep_quality': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.2, 0.3, 0.25, 0.15]),
            'anxiety_level': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.15, 0.25, 0.3, 0.2, 0.1]),
            'platforms_count': np.random.choice([1, 2, 3, 4, 5, 6], n_samples, p=[0.1, 0.2, 0.3, 0.25, 0.1, 0.05]),
            'productivity_impact': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.15, 0.25, 0.3, 0.2, 0.1]),
        }
        
        self.df = pd.DataFrame(data)
        
        # Calculate addiction risk
        addiction_score = (
            self.df['screen_time_hours'] * 0.40 +
            self.df['anxiety_level'] * 0.15 +
            (6 - self.df['sleep_quality']) * 0.15 +
            self.df['productivity_impact'] * 0.15 +
            self.df['platforms_count'] * 0.10 +
            (self.df['age'] < 25) * 0.05
        )
        
        # Classify based on screen time
        screen_time = self.df['screen_time_hours']
        conditions = [
            screen_time <= 2,
            (screen_time > 2) & (screen_time <= 5),
            screen_time > 5
        ]
        choices = ['low', 'medium', 'high']
        self.df['addiction_risk'] = np.select(conditions, choices)
        
        # Save the dataset
        self.df.to_csv('social_media_dataset.csv', index=False)
        print("✅ Dataset created and saved!")

def collect_all_user_details():
    """Collect all user details interactively"""
    print(f"\n{'='*60}")
    print("👤 PLEASE ENTER YOUR DETAILS FOR ANALYSIS")
    print(f"{'='*60}")
    
    user_data = {}
    
    try:
        # Age
        while True:
            age_input = input("1. Enter your age (15-65): ").strip()
            try:
                age = int(age_input)
                if 15 <= age <= 65:
                    user_data['age'] = age
                    break
                else:
                    print("❌ Please enter age between 15 and 65.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Gender
        while True:
            print("\n2. Select gender:")
            print("   1 - Male")
            print("   2 - Female")
            print("   3 - Other")
            gender_input = input("Enter choice (1-3): ").strip()
            if gender_input in ['1', '2', '3']:
                gender_map = {'1': 'Male', '2': 'Female', '3': 'Other'}
                user_data['gender'] = gender_map[gender_input]
                break
            else:
                print("❌ Please enter 1, 2, or 3.")
        
        # Screen Time (Primary input)
        while True:
            print("\n3. Enter your DAILY SOCIAL MEDIA SCREEN TIME:")
            print("   (Check your phone's screen time settings)")
            hours_input = input("Daily screen time in hours (0.5-24): ").strip()
            try:
                hours = float(hours_input)
                if 0.5 <= hours <= 24:
                    user_data['screen_time_hours'] = hours
                    break
                else:
                    print("❌ Please enter hours between 0.5 and 24.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Sleep Quality
        while True:
            print("\n4. How would you rate your SLEEP QUALITY?")
            print("   1 - Very Poor (Difficulty sleeping)")
            print("   2 - Poor (Frequent interruptions)")
            print("   3 - Average")
            print("   4 - Good")
            print("   5 - Excellent (Restful sleep)")
            sleep_input = input("Enter choice (1-5): ").strip()
            if sleep_input in ['1', '2', '3', '4', '5']:
                user_data['sleep_quality'] = int(sleep_input)
                break
            else:
                print("❌ Please enter a number between 1 and 5.")
        
        # Anxiety Level
        while True:
            print("\n5. How often do you feel ANXIOUS when away from social media?")
            print("   1 - Never")
            print("   2 - Rarely")
            print("   3 - Sometimes")
            print("   4 - Often")
            print("   5 - Always")
            anxiety_input = input("Enter choice (1-5): ").strip()
            if anxiety_input in ['1', '2', '3', '4', '5']:
                user_data['anxiety_level'] = int(anxiety_input)
                break
            else:
                print("❌ Please enter a number between 1 and 5.")
        
        # Platforms Count
        while True:
            print("\n6. How many SOCIAL MEDIA PLATFORMS do you use regularly?")
            print("   (e.g., Instagram, Facebook, TikTok, Twitter, etc.)")
            platforms_input = input("Number of platforms (1-8): ").strip()
            try:
                platforms = int(platforms_input)
                if 1 <= platforms <= 8:
                    user_data['platforms_count'] = platforms
                    break
                else:
                    print("❌ Please enter between 1 and 8 platforms.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Productivity Impact
        while True:
            print("\n7. Does social media usage affect your PRODUCTIVITY?")
            print("   1 - Not at all")
            print("   2 - Slightly")
            print("   3 - Moderately")
            print("   4 - Significantly")
            print("   5 - Extremely (Major impact on work/studies)")
            productivity_input = input("Enter choice (1-5): ").strip()
            if productivity_input in ['1', '2', '3', '4', '5']:
                user_data['productivity_impact'] = int(productivity_input)
                break
            else:
                print("❌ Please enter a number between 1 and 5.")
        
        print(f"\n{'='*60}")
        print("✅ ALL DETAILS COLLECTED SUCCESSFULLY!")
        print(f"{'='*60}")
        
        return user_data
        
    except KeyboardInterrupt:
        print("\n\n❌ Data collection cancelled.")
        return None

def display_prediction_results(user_data, prediction_result):
    """Display prediction results in a formatted way"""
    try:
        screen_time = user_data['screen_time_hours']
        
        print(f"\n{'='*60}")
        print("🎯 SOCIAL MEDIA ADDICTION ANALYSIS RESULTS")
        print(f"{'='*60}")
        
        # Display user details
        print("\n📋 YOUR PROFILE:")
        print(f"   Age: {user_data['age']}")
        print(f"   Gender: {user_data['gender']}")
        print(f"   Daily Screen Time: {screen_time} hours")
        print(f"   Sleep Quality: {user_data['sleep_quality']}/5")
        print(f"   Anxiety Level: {user_data['anxiety_level']}/5")
        print(f"   Platforms Used: {user_data['platforms_count']}")
        print(f"   Productivity Impact: {user_data['productivity_impact']}/5")
        
        # Check if prediction_result is valid
        if not prediction_result:
            print("\n❌ Error: No prediction results available")
            return
            
        risk_level = prediction_result.get('risk_level')
        probabilities = prediction_result.get('probabilities', {})
        
        if not risk_level:
            print("\n❌ Error: Could not determine risk level")
            return
        
        # Display risk level with emoji
        risk_emojis = {'low': '✅', 'medium': '⚠️', 'high': '🚨'}
        emoji = risk_emojis.get(risk_level, '❓')
        
        print(f"\n{emoji} ADDICTION RISK LEVEL: {risk_level.upper()} {emoji}")
        
        # Display probabilities
        print("\n📊 PROBABILITY BREAKDOWN:")
        if probabilities:
            for level, prob in probabilities.items():
                bar = "█" * int(prob * 20)
                percentage = f"{prob:.1%}"
                print(f"   {level.upper():<6}: {percentage:<6} {bar}")
        else:
            print("   Probability data not available")
        
        # Recommendations based on risk level - WITH ERROR HANDLING
        print(f"\n💡 PERSONALIZED RECOMMENDATIONS:")
        recommendations = {
            'low': [
                "✅ Your social media habits appear healthy",
                "✅ Maintain balanced usage patterns",
                "✅ Continue practicing digital wellness",
                "✅ Regular self-assessment is recommended"
            ],
            'medium': [
                "⚠️ Consider setting daily usage limits",
                "⚠️ Take regular breaks from social media",
                "⚠️ Turn off non-essential notifications",
                "⚠️ Schedule specific 'no-phone' times",
                "⚠️ Monitor impact on daily responsibilities"
            ],
            'high': [
                "🚨 High addiction risk detected!",
                "🚨 Consider professional counseling support",
                "🚨 Implement strict daily usage boundaries",
                "🚨 Use app blockers during work/study hours",
                "🚨 Engage in regular offline activities",
                "🚨 Practice digital detox on weekends",
                "🚨 Consider deleting most-used apps temporarily"
            ]
        }
        
        # Safe access to recommendations
        if risk_level in recommendations:
            for i, rec in enumerate(recommendations[risk_level], 1):
                print(f"   {i}. {rec}")
        else:
            print(f"   General recommendations:")
            print(f"   1. Monitor your social media usage regularly")
            print(f"   2. Take regular breaks from screens")
            print(f"   3. Maintain a healthy balance between online and offline activities")
        
        # Screen time benchmarks
        print(f"\n📈 RISK BENCHMARKS:")
        print("   🟢 LOW RISK    : ≤ 2 hours daily")
        print("   🟡 MEDIUM RISK : 2-5 hours daily") 
        print("   🔴 HIGH RISK   : > 5 hours daily")
        
        print(f"\n{'='*60}")
        
    except Exception as e:
        print(f"\n❌ Error displaying results: {e}")
        print("Please try again with valid inputs.")

def main():
    print("🚀 SOCIAL MEDIA ADDICTION PREDICTION ANALYSIS")
    print("=" * 60)
    print("📱 This tool analyzes your social media usage patterns")
    print("   and predicts addiction risk level.")
    print("=" * 60)
    
    # Initialize classes
    analysis = SocialMediaAddictionAnalysis()
    processor = DataProcessor()
    trainer = ModelTrainer()
    
    # Step 1: Load and prepare data
    print("\n📊 Step 1: Loading dataset...")
    analysis.load_local_dataset()
    
    # Step 2: Explore data
    print("\n🔍 Step 2: Exploring data...")
    processor.explore_data(analysis.df)
    
    # Step 3: Preprocess data
    print("\n🛠️ Step 3: Preprocessing data...")
    df_processed = processor.preprocess_data(analysis.df)
    
    # Prepare features and target
    X = df_processed[processor.feature_names]
    y = df_processed['addiction_risk']
    
    # Step 4: Train models
    print("\n🤖 Step 4: Training machine learning models...")
    results, X_test, y_test = trainer.train_models(X, y)
    
    # Get best model
    best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_model = results[best_model_name]['model']
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"🎯 Accuracy: {results[best_model_name]['accuracy']:.4f}")
    
    # Initialize predictor
    predictor = RiskPredictor(best_model, processor.scaler, processor.label_encoder, processor.feature_names)
    
    # Step 5: Collect user details and make prediction
    print("\n" + "=" * 60)
    print("👤 USER DETAILS COLLECTION")
    print("=" * 60)
    
    while True:
        # Collect ALL details every time
        user_data = collect_all_user_details()
        
        if user_data is None:
            print("👋 Thank you for using the Social Media Addiction Analyzer!")
            break
        
        # Make prediction with error handling
        try:
            print("\n🤖 Analyzing your data...")
            prediction_result = predictor.predict_risk(user_data)
            
            if prediction_result:
                # Display results
                display_prediction_results(user_data, prediction_result)
            else:
                print("❌ Prediction failed. Please check your inputs and try again.")
                
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            print("Please make sure all required fields are filled correctly.")
        
        # Ask if user wants to do another analysis
        print("\n" + "=" * 60)
        continue_choice = input("Would you like to analyze another profile? (y/n): ").lower().strip()
        
        if continue_choice != 'y':
            print("👋 Thank you for using the Social Media Addiction Analyzer!")
            print("📱 Remember to maintain healthy digital habits!")
            break
        
        print("\n" + "=" * 60)
        print("🔄 STARTING NEW ANALYSIS...")
        print("=" * 60)

if __name__ == "__main__":
    main()