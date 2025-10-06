# src/predictor.py
import pandas as pd
import numpy as np

class RiskPredictor:
    def __init__(self, model, scaler, label_encoder, feature_names):
        self.model = model
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.feature_names = feature_names
        self.risk_levels = {0: 'Low', 1: 'Medium', 2: 'High'}
        
    def collect_user_input(self):
        """Collect user input for prediction"""
        user_data = {}
        
        try:
            # Age
            while True:
                age_input = input("1. Enter your age (15-65): ").strip()
                if age_input.lower() == 'quit':
                    return None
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
                if gender_input.lower() == 'quit':
                    return None
                if gender_input in ['1', '2', '3']:
                    gender_map = {'1': 'Male', '2': 'Female', '3': 'Other'}
                    user_data['gender'] = gender_map[gender_input]
                    break
                else:
                    print("❌ Please enter 1, 2, or 3.")
            
            # Daily hours
            while True:
                hours_input = input("\n3. Enter daily social media usage in hours (0.5-14): ").strip()
                if hours_input.lower() == 'quit':
                    return None
                try:
                    hours = float(hours_input)
                    if 0.5 <= hours <= 14:
                        user_data['daily_hours'] = hours
                        break
                    else:
                        print("❌ Please enter hours between 0.5 and 14.")
                except ValueError:
                    print("❌ Please enter a valid number.")
            
            # Platforms used
            while True:
                platforms_input = input("\n4. How many social media platforms do you use regularly? (1-7): ").strip()
                if platforms_input.lower() == 'quit':
                    return None
                try:
                    platforms = int(platforms_input)
                    if 1 <= platforms <= 7:
                        user_data['platforms_used'] = platforms
                        break
                    else:
                        print("❌ Please enter between 1 and 7 platforms.")
                except ValueError:
                    print("❌ Please enter a valid number.")
            
            # Sleep quality (1-5 scale)
            while True:
                print("\n5. How would you rate your sleep quality?")
                print("   1 - Very Poor")
                print("   2 - Poor") 
                print("   3 - Average")
                print("   4 - Good")
                print("   5 - Excellent")
                sleep_input = input("Enter choice (1-5): ").strip()
                if sleep_input.lower() == 'quit':
                    return None
                if sleep_input in ['1', '2', '3', '4', '5']:
                    user_data['sleep_quality'] = int(sleep_input)
                    break
                else:
                    print("❌ Please enter a number between 1 and 5.")
            
            # Anxiety level (1-5 scale)
            while True:
                print("\n6. How often do you feel anxious when away from social media?")
                print("   1 - Never")
                print("   2 - Rarely")
                print("   3 - Sometimes")
                print("   4 - Often") 
                print("   5 - Always")
                anxiety_input = input("Enter choice (1-5): ").strip()
                if anxiety_input.lower() == 'quit':
                    return None
                if anxiety_input in ['1', '2', '3', '4', '5']:
                    user_data['anxiety_level'] = int(anxiety_input)
                    break
                else:
                    print("❌ Please enter a number between 1 and 5.")
            
            # FOMO level (1-5 scale)
            while True:
                print("\n7. How strong is your 'Fear Of Missing Out' (FOMO) on social media?")
                print("   1 - Very Weak")
                print("   2 - Weak")
                print("   3 - Moderate")
                print("   4 - Strong")
                print("   5 - Very Strong")
                fomo_input = input("Enter choice (1-5): ").strip()
                if fomo_input.lower() == 'quit':
                    return None
                if fomo_input in ['1', '2', '3', '4', '5']:
                    user_data['fomo_level'] = int(fomo_input)
                    break
                else:
                    print("❌ Please enter a number between 1 and 5.")
            
            # Productivity impact (1-5 scale)
            while True:
                print("\n8. Does social media usage affect your productivity?")
                print("   1 - Not at all")
                print("   2 - Slightly")
                print("   3 - Moderately")
                print("   4 - Significantly")
                print("   5 - Extremely")
                productivity_input = input("Enter choice (1-5): ").strip()
                if productivity_input.lower() == 'quit':
                    return None
                if productivity_input in ['1', '2', '3', '4', '5']:
                    user_data['productivity_impact'] = int(productivity_input)
                    break
                else:
                    print("❌ Please enter a number between 1 and 5.")
            
            # Night usage
            while True:
                print("\n9. Do you use social media late at night?")
                print("   1 - Yes")
                print("   2 - No")
                night_input = input("Enter choice (1-2): ").strip()
                if night_input.lower() == 'quit':
                    return None
                if night_input in ['1', '2']:
                    user_data['night_usage'] = 1 if night_input == '1' else 0
                    break
                else:
                    print("❌ Please enter 1 or 2.")
            
            # Fill missing features with default values
            default_values = {
                'depression_level': 2,  # Default to moderate
                'social_isolation': 2,  # Default to moderate  
                'weekend_usage': 1,     # Default to yes
                'neglect_responsibilities': 2  # Default to moderate
            }
            
            for feature, default_value in default_values.items():
                if feature not in user_data:
                    user_data[feature] = default_value
            
            return user_data
            
        except KeyboardInterrupt:
            print("\n\n👋 Prediction cancelled by user.")
            return None
    
    def predict_risk(self, user_data):
        """Predict addiction risk based on user input"""
        try:
            # Create DataFrame from user data
            user_df = pd.DataFrame([user_data])
            
            # Ensure all expected features are present
            for feature in self.feature_names:
                if feature not in user_df.columns:
                    user_df[feature] = 0  # Default value for missing features
            
            # Reorder columns to match training data
            user_df = user_df[self.feature_names]
            
            # Scale the features
            user_scaled = self.scaler.transform(user_df)
            
            # Make prediction
            prediction = self.model.predict(user_scaled)[0]
            probabilities = self.model.predict_proba(user_scaled)[0]
            
            # Get risk level name
            risk_level = self.risk_levels.get(prediction, 'Unknown')
            
            return {
                'risk_level': risk_level,
                'risk_code': prediction,
                'probabilities': {
                    'Low': probabilities[0],
                    'Medium': probabilities[1], 
                    'High': probabilities[2]
                },
                'user_data': user_data
            }
            
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
            return None
    
    def display_prediction_result(self, prediction_result):
        """Display prediction results in a user-friendly format"""
        if not prediction_result:
            print("❌ Could not generate prediction.")
            return
        
        print("\n" + "=" * 50)
        print("🎯 PREDICTION RESULTS")
        print("=" * 50)
        
        risk_level = prediction_result['risk_level']
        probabilities = prediction_result['probabilities']
        
        # Display risk level with emoji
        risk_emojis = {'Low': '✅', 'Medium': '⚠️', 'High': '🚨'}
        emoji = risk_emojis.get(risk_level, '❓')
        
        print(f"\n{emoji} Addiction Risk Level: {risk_level.upper()} {emoji}")
        
        # Display probabilities
        print("\nProbability Breakdown:")
        for level, prob in probabilities.items():
            bar = "█" * int(prob * 20)
            print(f"  {level}: {prob:.1%} {bar}")
        
        # Display recommendations based on risk level
        print(f"\n💡 RECOMMENDATIONS:")
        self.display_recommendations(risk_level, prediction_result['user_data'])
        
        print("\n" + "=" * 50)
    
    def display_recommendations(self, risk_level, user_data):
        """Display personalized recommendations"""
        recommendations = {
            'Low': [
                "✅ Maintain your current healthy social media habits",
                "✅ Continue with regular digital detox practices", 
                "✅ Balance online and offline activities effectively",
                "✅ Set usage reminders to maintain current patterns"
            ],
            'Medium': [
                "⚠️ Consider setting daily usage time limits",
                "⚠️ Take regular breaks from social media (15 min every 2 hours)",
                "⚠️ Turn off non-essential notifications",
                "⚠️ Schedule specific 'no-phone' times during the day",
                "⚠️ Monitor how social media affects your mood and productivity"
            ],
            'High': [
                "🚨 Consider seeking professional counseling support",
                "🚨 Implement strict daily usage boundaries (max 2-3 hours)",
                "🚨 Use app blockers during work/study hours",
                "🚨 Engage in regular offline social activities",
                "🚨 Practice mindfulness and digital detox weekends",
                "🚨 Consider deleting most-used apps temporarily",
                "🚨 Track your usage patterns with screen time tools"
            ]
        }
        
        # Basic recommendations
        for rec in recommendations[risk_level]:
            print(f"  • {rec}")
        
        # Personalized additional recommendations
        print(f"\n  📊 Personalized suggestions based on your input:")
        
        if user_data.get('daily_hours', 0) > 5:
            print(f"  • Reduce daily usage from {user_data['daily_hours']} hours to under 3 hours gradually")
        
        if user_data.get('sleep_quality', 5) <= 2:
            print(f"  • Avoid device usage 1 hour before bedtime to improve sleep quality")
        
        if user_data.get('anxiety_level', 1) >= 4:
            print(f"  • Practice anxiety-reduction techniques when feeling the urge to check social media")
        
        if user_data.get('platforms_used', 1) > 4:
            print(f"  • Consider reducing the number of platforms you use regularly")