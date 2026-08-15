# build_index — embeds a course's lecture notes into a searchable collection
from steps.build_index import build_index

course = input("Which course do you want to index? (e.g. CPSC310) ").strip()
build_index(course)