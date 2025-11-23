import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime

def fetch_earthquake_data():
    print("🔍 Fetching earthquake data from Kandilli Observatory...")
    url = 'http://www.koeri.boun.edu.tr/scripts/lasteq.asp'
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"⚠️ Error fetching data: {e}")
        return
    
    soup = BeautifulSoup(response.text, 'html.parser')
    pre_tag = soup.find('pre')
    
    if not pre_tag:
        print("⚠️ Earthquake data not found in the page!")
        return
    
    lines = pre_tag.get_text().strip().split('\n')
    earthquake_data = []

    # Process each line (skip the first 7 lines which contain headers)
    for line in lines[7:1007]:  # Get first 1000 earthquakes after headers
        columns = line.split()
        
        if len(columns) >= 9:  # Basic validation
            try:
                # Parse the data according to Kandilli's format
                date = columns[0]
                time = columns[1]
                lat = columns[2]
                lon = columns[3]
                depth = columns[4]
                md = columns[5] if columns[5] != '-.-' else ''
                ml = columns[6] if columns[6] != '-.-' else ''
                mw = columns[7] if columns[7] != '-.-' else ''
                region = ' '.join(columns[8:]).title()
                
                earthquake_data.append([date, time, lat, lon, depth, md, ml, mw, region])
            except IndexError:
                continue
    
    # Create a pandas DataFrame
    df = pd.DataFrame(earthquake_data, columns=[
        'Date', 'Time', 'Latitude(N)', 'Longitude(E)', 'Depth(km)',
        'MD', 'ML', 'Mw', 'Region'
    ])
    
    # Generate filename with current timestamp
    filename = f"earthquakes.xlsx"
    
    # Save to Excel
    try:
        df.to_excel(filename, index=False, engine='openpyxl')
        print(f"✅ Data successfully saved to {filename}")
        print(f"📊 Total earthquakes recorded: {len(earthquake_data)}")
    except Exception as e:
        print(f"⚠️ Error saving Excel file: {e}")

if __name__ == "__main__":
    fetch_earthquake_data()
