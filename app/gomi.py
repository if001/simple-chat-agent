from firecrawl import Firecrawl
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("FIRECRAWL_API")
base_url = os.getenv("FIRECRAWL_BASE_URL")
client = Firecrawl(api_key=api_key, api_url=base_url)
query = "文京区 天気 明日"

search_response = client.search(query=query, limit=2, location="ja")
fetch_ful_page = True

for v in search_response.web:
    url = v.url
    # content = v.description
    raw_content = v.description
    if fetch_full_page:
        try:
            scrape_result = client.scrape(
                url,
                formats=["markdown"],
                only_main_content=True,
                block_ads=True,
            )
            raw_content = scrape_result.markdown
        except Exception as e:
            print(f"query: {query}")
            print("scrape error", e)
            continue
    print(v.title)
    print(raw_content)
    print("=" * 20)
