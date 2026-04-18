#!/usr/bin/env python3
"""
Initialize MySQL database for SEISMOS application.
Run this once before starting the app.
"""

import mysql.connector
from mysql.connector import Error
from dotenv import load_dotenv
import os 

load_dotenv() # This loads the variables from .env

password = os.getenv("MYSQL_PASSWORD")
def create_database():
    """Create the seismos database if it doesn't exist."""
    connection = None
    try:
        # Connect to MySQL without specifying a database
        connection = mysql.connector.connect(
            host='localhost',
            user='root',
            password=password
        )

        if connection.is_connected():
            db_info = connection.get_server_info()
            print(f"[OK] Successfully connected to MySQL Server version {db_info}")

            cursor = connection.cursor()

            # Create database if it doesn't exist
            cursor.execute("CREATE DATABASE IF NOT EXISTS seismos")
            print("[OK] Database 'seismos' created or already exists")

            # Use the database
            cursor.execute("USE seismos")

            cursor.close()

    except Error as err:
        if err.errno == 2003:
            print("[ERROR] Cannot connect to MySQL. Make sure MySQL server is running.")
            print("        Start MySQL with: net start MySQL80 (Windows) or similar")
        else:
            print(f"[ERROR] {err}")
        return False

    finally:
        if connection and connection.is_connected():
            connection.close()

    return True

if __name__ == '__main__':
    print("[INFO] Initializing SEISMOS Database...")
    if create_database():
        print("\n[OK] Database initialization complete!")
        print("     You can now run: python app.py")
    else:
        print("\n[ERROR] Database initialization failed!")
