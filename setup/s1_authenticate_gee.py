"""
Step 1: Google Earth Engine Authentication & Initialization
Project: Precision & Smart Agriculture using Satellite Imagery
"""

import sys

def authenticate_gee():
    import ee

    print(" Authenticating with Google Earth Engine")
    print("   → A browser window will open.")
    print("   → Sign in with your Google account.")
    print("   → Copy the token and paste it here.\n")

    try:
        ee.Authenticate()
        print("Authentication successful!\n")
    except Exception as e:
        print(f"Authentication failed: {e}")
        sys.exit(1)


# Initialize and verify GEE connection

def initialize_and_test():
    import ee

    PROJECT_ID = "dip-project-01"  

    print("Initializing Earth Engine...")
    ee.Initialize(project=PROJECT_ID)

    print(" Testing connection with Sentinel-2 collection...")

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate("2024-01-01", "2024-03-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )

    count = collection.size().getInfo()
    print(f"Connection verified!")
    print(f"   → Sentinel-2 images found (Jan–Mar 2024, <20% cloud): {count}")
    print("\nStep 1 Complete! Environment is ready.")



# MAIN

if __name__ == "__main__":
    authenticate_gee()
    initialize_and_test()