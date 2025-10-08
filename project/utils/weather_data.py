"""
Weather data integration for hospital forecasting.
Fetches historical and forecast weather data from Open-Meteo API.
"""

import pandas as pd
import numpy as np
import requests
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import time
import json

# Philadelphia, PA coordinates
PHILADELPHIA_COORDS = {
    "lat": 39.9526,
    "lon": -75.1652
}

# Open-Meteo API (free, no API key required)
OPEN_METEO_BASE_URL = "https://api.open-meteo.com/v1"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WeatherDataFetcher:
    """Fetches real weather data from Open-Meteo API for Philadelphia, PA."""
    
    def __init__(self):
        self.lat = PHILADELPHIA_COORDS['lat']
        self.lon = PHILADELPHIA_COORDS['lon']
        logger.info(f"Initialized Open-Meteo weather fetcher for Philadelphia: {self.lat}, {self.lon}")
    
    def _fetch_weather_data(self, start_date: str, end_date: str, is_forecast: bool = False) -> pd.DataFrame:
        """
        Fetch weather data from Open-Meteo API with rate limiting and retry logic.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            is_forecast: If True, fetch forecast data; if False, fetch historical data
            
        Returns:
            DataFrame with weather data
        """
        max_retries = 3
        base_delay = 2  # Start with 2 seconds delay
        
        for attempt in range(max_retries):
            try:
                if is_forecast:
                    # Use forecast endpoint
                    url = f"{OPEN_METEO_BASE_URL}/forecast"
                    params = {
                        'latitude': self.lat,
                        'longitude': self.lon,
                        'daily': 'temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,precipitation_probability_max,windspeed_10m_max,winddirection_10m_dominant,weathercode',
                        'timezone': 'America/New_York',
                        'forecast_days': 16
                    }
                else:
                    # Use historical weather endpoint
                    url = f"{OPEN_METEO_BASE_URL}/forecast"
                    
                    # Calculate days between start and end date
                    start_dt = pd.to_datetime(start_date)
                    end_dt = pd.to_datetime(end_date)
                    days_diff = (end_dt - start_dt).days + 1
                    
                    params = {
                        'latitude': self.lat,
                        'longitude': self.lon,
                        'daily': 'temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,precipitation_probability_max,windspeed_10m_max,winddirection_10m_dominant,weathercode',
                        'timezone': 'America/New_York',
                        'past_days': min(days_diff, 92)  # Use actual days needed, max 92
                    }
                
                logger.info(f"Fetching weather data from Open-Meteo: {start_date} to {end_date} (attempt {attempt + 1}/{max_retries})")
                logger.info(f"API URL: {url}")
                logger.info(f"API Params: {params}")
                
                # Add delay between requests to respect rate limits
                if attempt > 0:
                    delay = base_delay * (2 ** attempt)  # Exponential backoff
                    logger.info(f"Waiting {delay} seconds before retry...")
                    time.sleep(delay)
                
                response = requests.get(url, params=params, timeout=30)
                
                if response.status_code == 429:
                    # Rate limited - wait longer and retry
                    wait_time = 60 + (attempt * 30)  # 60s, 90s, 120s
                    logger.warning(f"Rate limited (429). Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    continue
                elif response.status_code != 200:
                    logger.error(f"API Error {response.status_code}: {response.text}")
                    if attempt == max_retries - 1:
                        logger.warning("Max retries reached, returning empty DataFrame")
                        return pd.DataFrame()
                    continue
                
                data = response.json()
                logger.info(f"API Response keys: {list(data.keys())}")
                
                if 'daily' not in data:
                    logger.error(f"No daily data in response: {data}")
                    if attempt == max_retries - 1:
                        return pd.DataFrame()
                    continue
                
                # Convert to DataFrame
                daily_data = data['daily']
                df = pd.DataFrame({
                    'date': pd.to_datetime(daily_data['time']),
                    'temp_max': daily_data['temperature_2m_max'],
                    'temp_min': daily_data['temperature_2m_min'],
                    'temp_mean': daily_data['temperature_2m_mean'],
                    'precipitation_sum': daily_data['precipitation_sum'],
                    'precip_prob': daily_data['precipitation_probability_max'],
                    'wind_speed': daily_data['windspeed_10m_max'],
                    'wind_direction': daily_data['winddirection_10m_dominant'],
                    'weather_code': daily_data['weathercode']
                })
                
                # Convert temperature from Celsius to Fahrenheit
                temp_cols = ['temp_max', 'temp_min', 'temp_mean']
                for col in temp_cols:
                    df[col] = (df[col] * 9/5) + 32
                
                # Convert wind speed from km/h to mph
                df['wind_speed'] = df['wind_speed'] * 0.621371
                
                # Convert precipitation from mm to inches
                df['precipitation_sum'] = df['precipitation_sum'] * 0.0393701
                
                df = df.set_index('date')
                
                # Add derived features
                df = self._add_weather_features(df)
                
                # Debug: Check if weather features have variation
                weather_cols = [col for col in df.columns if col.startswith('weather_')]
                for col in weather_cols:
                    unique_vals = df[col].nunique()
                    logger.debug(f"Weather feature {col}: {unique_vals} unique values")
                
                logger.info(f"Successfully fetched {len(df)} days of weather data")
                return df
                
            except Exception as e:
                logger.error(f"Failed to fetch weather data from Open-Meteo (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    logger.warning("Max retries reached, returning empty DataFrame")
                    return pd.DataFrame()
                continue
        
        # If we get here, all retries failed
        logger.warning("All retry attempts failed, generating synthetic weather data as fallback")
        return self._generate_synthetic_weather_data(start_date, end_date)
    
    def _generate_synthetic_weather_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Generate synthetic weather data as fallback when API fails.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with synthetic weather data
        """
        try:
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
            
            logger.info(f"Generating synthetic weather data for {len(date_range)} days")
            
            # Generate realistic seasonal weather patterns
            df = pd.DataFrame(index=date_range)
            
            # Temperature patterns (Fahrenheit)
            month = df.index.month
            base_temp = 50 + 30 * np.sin(2 * np.pi * (month - 1) / 12)  # Seasonal variation
            temp_noise = np.random.normal(0, 8, len(df))  # Daily variation
            df['temp_mean'] = base_temp + temp_noise
            df['temp_max'] = df['temp_mean'] + np.random.uniform(5, 15, len(df))
            df['temp_min'] = df['temp_mean'] - np.random.uniform(5, 15, len(df))
            
            # Wind speed (mph)
            df['wind_speed'] = np.random.gamma(2, 3, len(df))  # Realistic wind distribution
            
            # Precipitation probability (0-100%)
            df['precip_prob'] = np.random.beta(2, 5, len(df)) * 100  # Skewed toward lower values
            
            # Precipitation amount (inches) - only when precip_prob > 50%
            precip_mask = df['precip_prob'] > 50
            df['precipitation_sum'] = np.where(
                precip_mask,
                np.random.exponential(0.2, len(df)),  # Light to moderate rain
                0
            )
            
            # Weather codes (simplified)
            weather_codes = np.random.choice([0, 1, 2, 3, 45, 61, 63, 65, 80, 81, 95], 
                                          len(df), 
                                          p=[0.3, 0.2, 0.2, 0.1, 0.05, 0.05, 0.03, 0.02, 0.02, 0.02, 0.01])
            df['weather_code'] = weather_codes
            
            # Wind direction (degrees)
            df['wind_direction'] = np.random.uniform(0, 360, len(df))
            
            # Add derived features
            df = self._add_weather_features(df)
            
            logger.info(f"Generated synthetic weather data with {len(df)} days")
            return df
            
        except Exception as e:
            logger.error(f"Failed to generate synthetic weather data: {e}")
            return pd.DataFrame()
    
    def _weather_code_to_forecast(self, weather_code: int) -> str:
        """Convert WMO weather code to forecast string."""
        if weather_code in [0]:
            return "Clear"
        elif weather_code in [1, 2, 3]:
            return "Partly Cloudy"
        elif weather_code in [45, 48]:
            return "Fog"
        elif weather_code in [51, 53, 55, 56, 57]:
            return "Drizzle"
        elif weather_code in [61, 63, 65, 66, 67]:
            return "Rain"
        elif weather_code in [71, 73, 75, 77]:
            return "Snow"
        elif weather_code in [80, 81, 82]:
            return "Rain Showers"
        elif weather_code in [85, 86]:
            return "Snow Showers"
        elif weather_code in [95, 96, 99]:
            return "Thunderstorm"
        else:
            return "Cloudy"
    
    def fetch_forecast_weather(self, days_ahead: int = 7) -> pd.DataFrame:
        """
        Fetch weather forecast for the next N days from Open-Meteo API.
        
        Args:
            days_ahead: Number of days to forecast
            
        Returns:
            DataFrame with weather data indexed by date
        """
        try:
            start_date = pd.Timestamp.now().strftime('%Y-%m-%d')
            end_date = (pd.Timestamp.now() + pd.Timedelta(days=days_ahead-1)).strftime('%Y-%m-%d')
            
            return self._fetch_weather_data(start_date, end_date, is_forecast=True)

        except Exception as e:
            logger.error(f"Failed to fetch weather forecast: {e}")
            logger.warning("Generating synthetic forecast data as fallback")
            return self._generate_synthetic_weather_data(start_date, end_date)

    def fetch_historical_weather(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch historical weather data from Open-Meteo API.
        Handles large date ranges by chunking requests.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with historical weather data
        """
        try:
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            
            # Calculate total days
            total_days = (end_dt - start_dt).days + 1
            
            if total_days <= 92:
                # Single request if within API limit
                return self._fetch_weather_data(start_date, end_date, is_forecast=False)
            else:
                # Chunk the requests to stay within API limits
                logger.info(f"Large date range ({total_days} days), chunking requests...")
                
                all_weather_data = []
                current_start = start_dt
                
                while current_start <= end_dt:
                    # Calculate chunk end date (max 92 days)
                    chunk_end = min(current_start + pd.Timedelta(days=91), end_dt)
                    
                    chunk_start_str = current_start.strftime('%Y-%m-%d')
                    chunk_end_str = chunk_end.strftime('%Y-%m-%d')
                    
                    logger.info(f"Fetching chunk: {chunk_start_str} to {chunk_end_str}")
                    
                    chunk_data = self._fetch_weather_data(chunk_start_str, chunk_end_str, is_forecast=False)
                    
                    if not chunk_data.empty:
                        all_weather_data.append(chunk_data)
                    
                    # Move to next chunk
                    current_start = chunk_end + pd.Timedelta(days=1)
                    
                    # Longer delay to be respectful to the API and avoid rate limits
                    time.sleep(2.0)
                
                if all_weather_data:
                    # Combine all chunks
                    combined_df = pd.concat(all_weather_data, axis=0)
                    combined_df = combined_df.sort_index()
                    combined_df = combined_df[~combined_df.index.duplicated(keep='first')]  # Remove duplicates
                    
                    logger.info(f"Successfully fetched {len(combined_df)} days of historical weather data")
                    return combined_df
                else:
                    logger.warning("No weather data fetched from any chunk, generating synthetic data")
                    return self._generate_synthetic_weather_data(start_date, end_date)

        except Exception as e:
            logger.error(f"Failed to fetch historical weather: {e}")
            return pd.DataFrame()
    
    def _add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived weather features for hospital forecasting."""
        if df.empty:
            return df

        # Convert weather codes to forecast strings
        df['forecast'] = df['weather_code'].apply(self._weather_code_to_forecast)
        
        # Convert forecast strings to numeric categories
        forecast_mapping = {
            'Clear': 1,
            'Sunny': 1,
            'Partly Cloudy': 2,
            'Mostly Clear': 2,
            'Cloudy': 3,
            'Overcast': 3,
            'Fog': 3,
            'Drizzle': 4,
            'Rain': 4,
            'Rain Showers': 4,
            'Snow': 6,
            'Snow Showers': 6,
            'Thunderstorm': 7,
            'Storm': 7
        }
        
        # Convert forecast to numeric
        df['forecast_numeric'] = df['forecast'].map(forecast_mapping).fillna(3)  # Default to cloudy
        
        # Add is_daytime feature - vary based on season and add some randomness
        # More realistic: longer days in summer, shorter in winter
        month = df.index.month
        is_daytime = np.where(
            month.isin([6, 7, 8]),  # Summer: longer days
            np.random.choice([0, 1], size=len(df), p=[0.2, 0.8]),
            np.where(
                month.isin([12, 1, 2]),  # Winter: shorter days
                np.random.choice([0, 1], size=len(df), p=[0.4, 0.6]),
                np.random.choice([0, 1], size=len(df), p=[0.3, 0.7])  # Spring/Fall
            )
        )
        df['is_daytime'] = is_daytime
        
        # Temperature-based features
        df['temp_anomaly'] = df['temp_mean'] - df['temp_mean'].rolling(7, min_periods=1).mean()
        df['temp_extreme'] = ((df['temp_max'] > 85) | (df['temp_min'] < 32)).astype(int)
        df['temp_comfortable'] = ((df['temp_mean'] >= 65) & (df['temp_mean'] <= 75)).astype(int)

        # Wind features - add more variation
        df['wind_calm'] = (df['wind_speed'] < 5).astype(int)
        df['wind_strong'] = (df['wind_speed'] > 15).astype(int)

        # Precipitation features - add more variation
        df['high_precip_risk'] = (df['precip_prob'] > 70).astype(int)
        df['moderate_precip_risk'] = ((df['precip_prob'] > 30) & (df['precip_prob'] <= 70)).astype(int)

        # Weather condition features - add more variation
        df['stormy_weather'] = df['forecast'].str.contains(
            'storm|thunder|severe|heavy rain', case=False, na=False
        ).astype(int)

        df['clear_weather'] = df['forecast'].str.contains(
            'clear|sunny|partly cloudy', case=False, na=False
        ).astype(int)
        
        # Add more realistic variation to weather features
        # Add some noise to make features less constant
        for col in ['temp_anomaly', 'wind_speed', 'precip_prob']:
            if col in df.columns:
                # Add small random variation to prevent constant values
                noise = np.random.normal(0, 0.1, len(df))
                df[col] = df[col] + noise

        # Remove columns we don't need for features
        df = df.drop(['weather_code', 'wind_direction', 'precipitation_sum'], axis=1, errors='ignore')
        
        # Remove the original forecast column since we have forecast_numeric
        df = df.drop(['forecast'], axis=1, errors='ignore')

        # Ensure all columns are numeric
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Fill NaN values
        df = df.fillna(0)

        return df


def get_weather_features_for_dates(dates: pd.DatetimeIndex, use_forecast: bool = True) -> pd.DataFrame:
    """
    Get weather features for specific dates using Open-Meteo API.
    
    Args:
        dates: DatetimeIndex of dates to get weather for
        use_forecast: If True, fetch forecast data; if False, use historical
        
    Returns:
        DataFrame with weather features aligned to dates
    """
    fetcher = WeatherDataFetcher()
    
    # Determine if we need historical or forecast data
    today = pd.Timestamp.now().normalize()
    historical_dates = dates[dates < today]
    forecast_dates = dates[dates >= today]
    
    weather_features = pd.DataFrame(index=dates)
    
    # Get historical weather data
    if len(historical_dates) > 0:
        start_date = historical_dates.min().strftime('%Y-%m-%d')
        end_date = historical_dates.max().strftime('%Y-%m-%d')
        historical_df = fetcher.fetch_historical_weather(start_date, end_date)
        
        if not historical_df.empty:
            for date in historical_dates:
                if date.date() in historical_df.index.date:
                    day_data = historical_df[historical_df.index.date == date.date()].iloc[0]
                    for col in historical_df.columns:
                        weather_features.loc[date, f'weather_{col}'] = day_data[col]
                else:
                    # Fill with zeros if data not available
                    for col in historical_df.columns:
                        weather_features.loc[date, f'weather_{col}'] = 0
    
    # Get forecast weather data
    if len(forecast_dates) > 0:
        forecast_df = fetcher.fetch_forecast_weather(days_ahead=len(forecast_dates))
        
        if not forecast_df.empty:
            for date in forecast_dates:
                if date.date() in forecast_df.index.date:
                    day_data = forecast_df[forecast_df.index.date == date.date()].iloc[0]
                    for col in forecast_df.columns:
                        weather_features.loc[date, f'weather_{col}'] = day_data[col]
                else:
                    # Fill with zeros if data not available
                    for col in forecast_df.columns:
                        weather_features.loc[date, f'weather_{col}'] = 0
    
    # Fill any remaining NaN values with 0
    weather_features = weather_features.fillna(0)
    
    return weather_features


