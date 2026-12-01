#!/bin/bash
# Starts OpenAmika like Start_OpenAmika.command, with her desktop pet window instead of the web page in the browser:
# only her, transparent and always on top (launch.py --pet, pet.py). The window needs pywebview, once:
#     envs/brain/bin/python -m pip install -r brain/requirements-pet.txt
# Without it the launcher says so and opens the page in the browser as usual.
exec "$(dirname "$0")/Start_OpenAmika.command" --pet "$@"
