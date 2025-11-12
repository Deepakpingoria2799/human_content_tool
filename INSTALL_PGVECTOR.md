# Installing pgvector Extension for PostgreSQL

The pgvector extension enables efficient vector similarity search in PostgreSQL. If you don't have it installed, the system will work with a fallback (JSONB storage), but vector similarity search will be limited.

## Installation Methods

### Option 1: Using Pre-built Binaries (Windows)

1. Download pgvector from: https://github.com/pgvector/pgvector/releases
2. Extract the files
3. Copy the DLL files to your PostgreSQL `lib` directory (usually `C:\Program Files\PostgreSQL\<version>\lib`)
4. Copy the SQL files to your PostgreSQL `share/extension` directory (usually `C:\Program Files\PostgreSQL\<version>\share\extension`)
5. Restart PostgreSQL service

### Option 2: Using Package Manager (Linux/Mac)

**Ubuntu/Debian:**
```bash
sudo apt-get install postgresql-<version>-pgvector
```

**macOS (Homebrew):**
```bash
brew install pgvector
```

### Option 3: Build from Source

1. Clone the repository:
```bash
git clone --branch v0.5.1 https://github.com/pgvector/pgvector.git
cd pgvector
```

2. Build and install:
```bash
make
sudo make install
```

3. Enable the extension in PostgreSQL:
```sql
CREATE EXTENSION vector;
```

## Verify Installation

After installation, verify it works:

```sql
-- Connect to your database
psql -U postgres -d blog_generator

-- Check if extension is available
SELECT * FROM pg_available_extensions WHERE name = 'vector';

-- Enable the extension
CREATE EXTENSION vector;

-- Verify it's enabled
\dx
```

## After Installation

Once pgvector is installed, you can update your existing database:

```sql
-- Connect to blog_generator database
\c blog_generator

-- Enable extension
CREATE EXTENSION vector;

-- Recreate the user_blogs table with vector type
ALTER TABLE user_blogs ALTER COLUMN tone_embedding TYPE vector(384) USING tone_embedding::text::vector;
```

Or simply run `python setup_db.py` again - it will detect pgvector and use it automatically.

## Troubleshooting

- **"extension vector is not available"**: pgvector is not installed. Follow installation steps above.
- **Permission denied**: Make sure you're running as a user with CREATE EXTENSION privileges.
- **DLL not found (Windows)**: Ensure DLL files are in the PostgreSQL lib directory and PostgreSQL service is restarted.

## Note

The system works without pgvector using JSONB storage, but vector similarity search will be less efficient. For production use, installing pgvector is recommended.

