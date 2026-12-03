# Driving Jezero – Mars Rover Path Optimization

## Overview

Driving Jezero is an interactive program that calculates and compares alternative routes for NASA's Perseverance rover using real Martian elevation data and the A* pathfinding algorithm.

The program allows users to compare:

- Perseverance's recorded path
- The fastest calculated path
- The most energy-efficient calculated path

Users can explore Martian terrain, select starting and ending locations, and compare route distances, travel times, and energy consumption.

---

## 1. Required Downloads

Before running the program, download the following:

### Python

[Download Python](https://www.python.org/downloads/)

Python 3.12 is recommended. During installation on Windows, select **Add Python to PATH**.

### Project Repository

[Download the Driving Jezero Repository](https://github.com/Joel-Hahn/Mars-Rover-Final-Project)

1. Ensure the `main` branch is selected.
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the downloaded folder.

Alternatively, users with Git installed can clone the repository:

```bash
git clone https://github.com/Joel-Hahn/Mars-Rover-Final-Project.git
```

### Mars Digital Terrain Model (DTM)

[Download the HiRISE Digital Terrain Model](https://planetarymaps.usgs.gov/mosaic/mars2020_trn/HiRISE/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif)

This file is approximately 1.8 GB and contains the Martian elevation data required for route calculations.

Rename the downloaded file to:

```text
JEZ_hirise_soc_006_DTM_1m.tif
```

Place it inside the project's `data/dtm/` folder. Create the folder if it does not already exist.

The file location should be:

```text
Mars-Rover-Final-Project/
└── data/
    └── dtm/
        └── JEZ_hirise_soc_006_DTM_1m.tif
```

### Optional Software

These programs are helpful but are not required:

- [Visual Studio Code](https://code.visualstudio.com/)
- [Git](https://git-scm.com/downloads)

VS Code is recommended for users who want to view, modify, or test the source code.

---

## 2. Installing Python Dependencies

Open a terminal inside the downloaded project folder.

If using Visual Studio Code, open the project folder and select **Terminal > New Terminal**.

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

Install Pillow for terrain image rendering:

```bash
python -m pip install pillow
```

If the `python` command is not recognized, Windows users can try `py`, while macOS and Linux users can try `python3`.

---

## 3. Running the Program

Download and prepare the NASA rover location data:

```bash
python fetch.py
```

Launch the program:

```bash
python main.py
```

The program should open in its own interactive desktop window.

The NASA location data is cached locally, so the data preparation step does not need to be repeated every time the program is launched.

For future sessions, simply open a terminal inside the project folder and run:

```bash
python main.py
```

---

## 4. Using the Program

### Selecting and Calculating Routes

1. Explore the map using the scroll wheel and click-and-drag controls.
2. Select a starting location anywhere within the available terrain.
3. Select an ending location within 500 meters of the starting location.
4. Press **Calculate routes**.
5. Compare the calculated paths and their statistics.
6. Select **Energy graphs** to view energy consumption comparisons.

Selectable markers are distributed approximately every 50 meters along Perseverance's recorded journey. Users may also select locations directly on the map.

There is no minimum distance requirement between the two locations, but they must be distinct and no more than 500 meters apart.

### Route Comparisons

| Route | Description |
|---|---|
| NASA Recorded Path | Perseverance's recorded journey between the selected locations, when available |
| Fastest Path | The calculated route requiring the least driving time |
| Lowest-Energy Path | The calculated route requiring the least electrical energy |

Each route displays its available statistics, including:

- Total distance
- Estimated travel time
- Estimated energy consumption
- Elevation change

Routes can be individually toggled on and off, and their information cards can be dragged around the map.

### Map Controls

| Control | Function |
|---|---|
| Scroll Wheel | Zoom in and out |
| Click and Drag | Move around the map |
| + and - | Adjust zoom level |
| Fit Map | Fit the map to the window |
| DTM | Manually select a terrain file |
| Refresh NASA | Update the recorded rover data |
| 2 m Grid | Display the terrain reference grid at close zoom |
| Clear | Reset selected points and calculated routes |
| Calculate Routes | Calculate and display optimized routes |
| Energy Graphs | Open energy consumption graphs |

### Energy Graphs

The program provides three types of energy graphs:

- **Total Energy Consumption:** Compares the total energy required for each route.
- **Cumulative Energy Consumption:** Displays how energy consumption increases throughout each route.
- **Energy per Meter:** Identifies sections of terrain requiring greater energy consumption per unit distance.

The graphs can be individually adjusted, zoomed, and saved as image files using the Matplotlib toolbar.

---

## 5. Troubleshooting

| Problem | Solution |
|---|---|
| Python is not recognized | Verify Python is installed and added to PATH |
| Missing Python modules | Run `python -m pip install -r requirements.txt` |
| Terrain image is not displayed | Install Pillow using `python -m pip install pillow` |
| DTM cannot be located | Verify its filename and folder location or select it manually through the UI |
| NASA data does not load | Check the internet connection and run `python fetch.py` |
| Calculate Routes is disabled | Ensure the DTM is loaded and two valid points are selected |
| No optimized route is found | Select different locations; the terrain may be impassable |
| NASA recorded path is unavailable | Select two locations along the same continuous recorded path |
| Energy graphs are unavailable | Calculate a route with valid energy consumption data |
| Program window does not open | Verify that Tkinter is installed and that the correct Python environment is being used |

---

## 6. Optional: Creating a Virtual Environment

A virtual environment is recommended for users who want to keep the project's Python libraries separate from other projects.

Create a virtual environment before installing the dependencies:

```bash
python -m venv .venv
```

### Windows (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### macOS and Linux

```bash
source .venv/bin/activate
```

Once activated, install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install pillow
```

Run the program normally while the virtual environment is active:

```bash
python main.py
```

---

## 7. Optional: Running Verification Tests

The project includes automated tests to verify the accuracy and functionality of its computational modules.

Install Pytest:

```bash
python -m pip install pytest
```

Run all available tests:

```bash
python -m pytest tests/ -v
```

Individual test files can also be executed separately, if present in the repository.

### Terrain Tests

```bash
python -m pytest tests/test_terrain.py -v
```

### Traversability Tests

```bash
python -m pytest tests/test_traversability.py -v
```

### Optimization Tests

```bash
python -m pytest tests/test_optimization.py -v
```

### User Interface Tests

```bash
python -m pytest tests/test_mars_rover_ui.py -v
```

These tests verify functionality including:

- Terrain elevation and slope calculations
- Movement passability
- Rover speed, travel time, and energy consumption
- Obstacle avoidance
- A* pathfinding optimality
- User selection restrictions
- Map coordinate conversions
- Energy graph calculations
- Integration between program modules

Many tests use artificial terrain grids with known expected results, allowing the calculations to be verified independently of the full Martian terrain dataset.

---

## 8. Program Structure

| File | Purpose |
|---|---|
| `main.py` | Launches the program |
| `fetch.py` | Downloads and caches NASA rover data |
| `cases.py` | Defines predefined route comparison cases |
| `crop_dtm.py` | Generates smaller terrain regions from the complete DTM |
| `run_data.py` | Coordinates additional data preparation |
| `terrain.py` | Processes elevation and slope data |
| `traversability.py` | Determines passability, speed, travel time, and energy consumption |
| `optimization.py` | Implements the A* pathfinding algorithm |
| `mars_rover_ui.py` | Manages user interaction, map visualization, and route displays |
| `plots.py` | Provides additional data visualization |
| `requirements.txt` | Lists required Python libraries |
| `tests/` | Contains automated verification tests |

### Computational Process

```text
User selects starting and ending locations
                    |
                    v
               terrain.py
       Elevation and slope calculations
                    |
                    v
           traversability.py
     Passability, speed, time, and energy
                    |
                    v
            optimization.py
          A* path optimization
                    |
                    v
           mars_rover_ui.py
      Route visualization and graphs
```

The terrain is divided into 2 x 2 meter tiles. The traversability module calculates the physical cost of moving between neighboring tiles, and the optimization module uses these costs to determine the best overall routes.

### Additional Data Preparation

Users interested in generating predefined test cases, photographs, and individual terrain crops can run:

```bash
python run_data.py
```

---

## 9. Program Limitations

Although the program uses real Martian terrain and NASA rover location data, its calculated travel times and energy consumption are based on engineering models rather than measured rover telemetry.

Limitations include:

- Terrain passability is primarily determined using elevation and slope.
- Individual rocks and surface hazards may not be represented.
- Rover speeds and energy consumption are modeled estimates.
- Route calculations are limited to available DTM coverage and the loaded terrain region.
- The fastest and most energy-efficient paths may be identical.
- Battery recharging is not included in the standard optimization calculations.
- The 2 x 2 meter terrain grid limits spatial resolution.

This program is intended for educational and engineering analysis purposes rather than operational rover navigation.

---

## 10. Data Sources

- [NASA Perseverance Rover Mission](https://mars.nasa.gov/mars2020/)
- [USGS Astrogeology Science Center](https://astrogeology.usgs.gov/)
- [USGS HiRISE Digital Terrain Model](https://astrogeology.usgs.gov/search/map/mars_2020_terrain_relative_navigation_hirise_dtm_mosaic)
