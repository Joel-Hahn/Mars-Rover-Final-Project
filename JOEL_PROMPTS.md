Prompt 1 — Creating the original UI
November 17, 2026 · 10:30 AM MST*

File affected: mars_rover_ui.py

Original prompt:
I want to make a python file that creates a UI for my final project. The UI should include a place to include a map of mars. I don't have that file yet, so make the map a placeholder for now, with the ability to alter it later on. The main functionality of the UI is for the user to see a map with points on it. The points are positions the perseverance rover has been. I don't have the data for those points yet either, so have placeholders instead. The plan is for the user to be able to select two points, that are at most 500m apart, at at minimum 50m apart. My group hasn't decided yet, but the probable distance between each point should be about 50m. After selecting the two points, the UI will display multiple paths: the actual path of the rover, the fastest path, the most energy efficient path, and potentially a path that combines speed and efficiency. The files for these paths have not been created yet, so make placeholders for the paths and the ability to display the calculated paths in the UI. For now, that should be all the functionality, but make sure it is easy to add to as there will be more functionality in the future. This will also be initialized in the main file, so make sure the file is able to connect to main well. The UI should be in a separate window, not in a browser.
Specifications established: Desktop UI using Tkinter, placeholder Mars terrain, placeholder rover positions, 50–500 m point separation, and route visualization.

Impact on the program: Created the initial user interface that could display rover positions and compare different paths. The program was structured to connect with main.py and incorporate real terrain and pathfinding calculations later.

Prompt 2 — Establishing traversability calculations
November 17, 2026 · 1:29 PM MST

Files involved: terrain.py and planned traversability.py

Original prompt:
I need help deciding what is a safe path for a rover, how fast a rover will move over a distance, and how much energy the rover will use. https://github.com/Joel-Hahn/Mars-Rover-Final-Project is the GitHub repository my team and I have been working on. I want to use information from terrain.py, and other files as needed, to make a system that figures out which 2x2m areas are passable, how fast the rover would move over it, and how much energy would be required to traverse it. For now, I just want information on which tiles would be considered impassable, and how the speed and energy calculations for the tiles would be done.

Specifications established: Terrain passability, rover speed, travel time, and energy consumption based on 2×2 m terrain tiles.

Impact on the program: Established the mathematical foundation for the traversability system. AI proposed slope-based passability thresholds, speed reduction multipliers, and energy equations using rolling resistance, elevation change, and operating power.

This prompt established design requirements rather than directly changing a Python file.

Prompt 3 — Creating traversability.py
November 17, 2026 · 1:55 PM MST*

File affected: traversability.py

Original prompt:
I want you to create a traversability.py file for the project. For now, it should just take into account the slope, change in elevation, and if the rover can pass through the tile. Make the file easily able to be updated with information about the specific conditions of what kind of material the rover would be driving over, affecting the traversability of that 2x2m tile. The tile should also output the speed of the rover over that tile, the time it takes to go over that tile, the energy consumed over that tile, etc. The file should fit well within the GitHub repository, using the existing files to assist with the calculations.
Specifications established: Passability determination, slope and elevation changes, per-tile speed, time, energy consumption, and future surface-material integration.

Impact on the program: Created traversability.py, which evaluates terrain safety and calculates movement costs. This provided the calculations necessary for the optimization algorithms to distinguish faster routes from more energy-efficient ones.

Prompt 4 — Creating optimization.py
November 17, 2026 · 2:15 PM MST*

File affected: optimization.py

Original prompt:
The next file I want you to write is the optimization.py file. For the first two paths, the calculation shouldn't consider stopping to recharge battery. The first path is the path that takes the least amount of time. The second path should be the one that uses the least amount of energy. With these paths, there should also be information on how long it takes, how much energy it uses, etc. I want you to make the file able to be updated with a third path that takes into account charging the batter. Before that, I want to get the first two paths working. Make sure to use the traversability.py file in the optimization branch, and whatever other files from the repository are needed.
Specifications established: Two pathfinding objectives: minimum travel time and minimum energy consumption. Battery recharging was explicitly excluded initially.

Impact on the program: Created the A* optimization algorithms that use traversability information to calculate the fastest and most energy-efficient routes. Both routes return statistics such as travel time, distance, and energy consumption.

Prompt 5 — Connecting optimization outputs to the UI
November 17, 2026 · 2:38 PM MST

File affected: mars_rover_ui.py

Original prompt:
My next step is to set up these outputs with the UI. For the UI, the map of mars should show about 250m in each direction of the center. The UI should have real points the perseverance rover has been, spaced out by about 50m. The User should be able to pick any two points, as long as they are no more than about 500 m apart. After these two points are chosen. The program should calculate the routes of the rover and display them in the UI, including information like time taken, energy used, etc. The UI should also include the actual path taken by the rover, including information along with that path. Use the existing UI file as the basis of what the UI already is.
Specifications changed: Replaced placeholder positions with recorded Perseverance route data, introduced a 500×500 m map view, and connected the UI to the optimization results.

Impact on the program: Allowed users to select recorded rover locations and calculate actual modeled paths using the terrain, traversability, and optimization modules. The UI could now compare the real recorded route, fastest route, and lowest-energy route with associated statistics.

Prompt 6 — Making the map interactive
November 19, 2026 · 6:41 PM MST

File affected: mars_rover_ui.py

Original prompt:
I'm now working in my UI branch in the GitHub repository. I want to make the map much more interactive now. I want the user to be able to see the whole map, zoom in and out, and be able to pan when zoomed in. I want the user to be able to pick any point across the whole map. Once that first point is picked, they user will be limited to up to a 500 m radius. There shouldn't be any lower bound that limits how close the selected points are, but keep the points about 50 m apart. I also want to clean up the UI. Make the map more of the screen, have the buttons at the bottom, and show the route data on the map itself. Have a box that points to each route showing the information and the toggle to turn it on or off. I also don't want the real path to be on initially. Before the user selects both points, the real path shouldn't be showing. Try to keep all of the changes to just the ui file, but if other files need to be changed slightly, thats ok.
Specifications changed: Full-map navigation, zooming, panning, removal of the minimum point separation, 500 m selection radius, improved layout, route information boxes, and visibility controls.

Impact on the program: Turned the initial fixed-map UI into an interactive mapping application. Users could explore terrain freely, select locations, and control which routes were displayed. The recorded NASA route was hidden by default.

Prompt 7 — Full Perseverance path and 2×2 m grid
November 20, 2026 · 12:28 PM MST

File affected: mars_rover_ui.py

Original prompt:
I want to keep the updated UI, but now I want it to show points across the whole path perseverance has been on. Don't just use points from the 4 cases for testing, make more points the user can click on and find paths for. I also want you to update the ui again. If possible, I want the user to be able to move the informative path boxes around, so they can be anywhere on the map screen they want. I also want you to work on the grid when zoomed close up. If possible I want the 2x2m squares showing when zoomed up close enough.
Specifications changed: Expanded selectable locations beyond the four test cases, added draggable route information boxes, and introduced a visible 2×2 m grid.

Impact on the program: Integrated full recorded Perseverance traverse data, increased the number of available rover positions, and improved map interaction. The grid helped visualize the individual terrain tiles used by the optimization and traversability algorithms.

Prompt 8 — Adding energy graphs
November 23, 2026 · 4:43 PM MST

File affected: mars_rover_ui.py

Original prompt:
I want you to add the energy graphs in the updated UI
Specifications established: Graphical energy comparisons between calculated rover routes.

Impact on the program: Added Matplotlib graphs showing total energy consumption, cumulative energy versus distance, and energy consumption per meter. These graphs gave users a visual way to compare the efficiency of different routes and identify high-energy sections.

Prompt 9 — Adding battery-aware pathfinding
December 1, 2026 · 9:03 AM MST

Files affected: optimization.py and mars_rover_ui.py

Original prompt:
Next I want to add a path for the rover's fastest path, but including when the battery has to recharge. Figure out how much power the rover has at in each 2x2m tile and once it gets down to a certain amount, the rover has to recharge. Include the time it takes for the rover to recharge. Everything in main is now updated.
Specifications changed: Added a third optimization objective that minimizes total travel time while accounting for battery energy, charging thresholds, and charging duration. Also added a fourth displayed route to the UI.

Impact on the program: Expanded the pathfinding system to account for remaining battery energy at each tile, charging stops, and total charging time. The UI was updated to display the new route, charging locations, battery statistics, and a battery-level graph.

Prompt 10 — Running fetch.py before the UI
December 1, 2026 · 4:00 PM MST*

File affected: main.py

Original prompt:
I found that running fetch.py helped with the dtm and allowed it to be imported into the map. Can you help call fetch.py in main before running the ui.
Specifications changed: Added automatic execution of fetch.py before the graphical interface launches.

Impact on the program: Updated the program's initialization process so rover data fetching and cache preparation occur before the UI opens. This reduced the need to run fetch.py manually before running the application.
