from crewai import Crew
from agents import create_agents

def create_crew():
    agents = create_agents()
    crew = Crew(agents=agents)
    return crew
