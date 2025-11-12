"""Direct database migration script to add new columns."""
import psycopg2
from src.utils.config import Config


def migrate_database():
    """Add new columns to generated_blogs table."""
    try:
        conn = psycopg2.connect(
            host=Config.DB_HOST,
            port=Config.DB_PORT,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME
        )
        cursor = conn.cursor()
        
        print("Adding new columns to generated_blogs table...")
        
        # Add sentiment_polarity
        try:
            cursor.execute("ALTER TABLE generated_blogs ADD COLUMN IF NOT EXISTS sentiment_polarity FLOAT;")
            print("✅ Added sentiment_polarity column")
        except Exception as e:
            print(f"⚠️  sentiment_polarity: {e}")
        
        # Add sentiment_subjectivity
        try:
            cursor.execute("ALTER TABLE generated_blogs ADD COLUMN IF NOT EXISTS sentiment_subjectivity FLOAT;")
            print("✅ Added sentiment_subjectivity column")
        except Exception as e:
            print(f"⚠️  sentiment_subjectivity: {e}")
        
        # Add sentiment_status
        try:
            cursor.execute("ALTER TABLE generated_blogs ADD COLUMN IF NOT EXISTS sentiment_status VARCHAR(20);")
            print("✅ Added sentiment_status column")
        except Exception as e:
            print(f"⚠️  sentiment_status: {e}")
        
        # Add ai_score_percent
        try:
            cursor.execute("ALTER TABLE generated_blogs ADD COLUMN IF NOT EXISTS ai_score_percent FLOAT;")
            print("✅ Added ai_score_percent column")
        except Exception as e:
            print(f"⚠️  ai_score_percent: {e}")
        
        # Add human_score_percent
        try:
            cursor.execute("ALTER TABLE generated_blogs ADD COLUMN IF NOT EXISTS human_score_percent FLOAT;")
            print("✅ Added human_score_percent column")
        except Exception as e:
            print(f"⚠️  human_score_percent: {e}")
        
        # Update existing NULL tone_similarity values
        try:
            cursor.execute("UPDATE generated_blogs SET tone_similarity = 0.0 WHERE tone_similarity IS NULL;")
            print(f"✅ Updated {cursor.rowcount} rows with NULL tone_similarity")
        except Exception as e:
            print(f"⚠️  tone_similarity update: {e}")
        
        # Set default for tone_similarity
        try:
            cursor.execute("ALTER TABLE generated_blogs ALTER COLUMN tone_similarity SET DEFAULT 0.0;")
            print("✅ Set default for tone_similarity")
        except Exception as e:
            print(f"⚠️  tone_similarity default: {e}")
        
        conn.commit()
        print("\n✅ Migration completed successfully!")
        
        # Verify columns exist
        cursor.execute("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'generated_blogs'
            ORDER BY column_name;
        """)
        columns = [row[0] for row in cursor.fetchall()]
        print(f"\n📋 Current columns in generated_blogs table:")
        for col in columns:
            print(f"   - {col}")
        
        cursor.close()
        conn.close()
        
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    print("Running database migration...")
    if migrate_database():
        print("\n✅ Database migration completed successfully!")
    else:
        print("\n❌ Database migration failed. Please check your PostgreSQL configuration.")

