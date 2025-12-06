from linkedin_api import Linkedin


api = Linkedin('maraficse341@gmail.com', '!123@# Vital information resources !!')

def fetch_linkedin_jobs(user_question, chunk_size=500):
    """
    Fetch LinkedIn jobs based on user's question without using regex.
    Automatically detects keyword and location using simple string parsing.
    
    Parameters:
    - user_question (str): e.g., "Data Scientist jobs in New York"
    - chunk_size (int): Max characters per content chunk
    
    Returns:
    - dict: {
        "summary": str,
        "chunks": list of str,
        "jobs": list of dict(title, company, location, url)
      }
    """
    # Convert question to lowercase for parsing
    question = user_question.lower()
    
    # Check if ' in ' is present to separate location
    if ' in ' in question:
        parts = question.split(' in ')
        keyword = parts[0].replace("jobs", "").replace("find", "").replace("positions", "").strip()
        location = parts[1].strip()
    else:
        keyword = question.replace("jobs", "").replace("find", "").replace("positions", "").strip()
        location = None
    
    # Fetch jobs from LinkedIn
    jobs_raw = api.search_jobs(keywords=keyword, location=location)
    
    jobs = []
    content_text = ""
    
    for job in jobs_raw:
        job_info = {
            "title": job.get("title"),
            "company": job.get("companyName"),
            "location": job.get("location"),
            "url": job.get("applyUrl")
        }
        jobs.append(job_info)
        content_text += f"{job_info['title']} at {job_info['company']} in {job_info['location']}\n"
    
    # Chunking content
    chunks = [content_text[i:i+chunk_size] for i in range(0, len(content_text), chunk_size)]
    
    # Summary (first 500 chars)
    summary = content_text[:500] + "..." if len(content_text) > 500 else content_text
    
    return {
        "summary": summary,
        "chunks": chunks,
        "jobs": jobs
    }

question = "Data Scientist jobs in New York"
data = fetch_linkedin_jobs(question)

print("Summary:", data)
