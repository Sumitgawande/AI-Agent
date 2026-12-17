from fastmcp import FastMCP

from app.database import get_ito_group_secure_score

mcp = FastMCP("ITO Secure score")


@mcp.tool
def ito_group_secure_score() -> str:
    """Get ITP latest ITO secure score from the database"""
    return get_ito_group_secure_score()


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8001)
