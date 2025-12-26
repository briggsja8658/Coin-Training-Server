# Coin Training Server
- High level
    * Coin Training Server is a local experiment to preprocess Gemini candle data and train lightweight price models.
    * It focuses on quick iteration and data filtering instead of production deployment.
    * Candle data is pulled from a MongoDB database and filtered to remove specific time ranges.
    * Training runs multiple markets in parallel threads.
    * Outputs include per-market NumPy arrays and PyTorch model files.


# Features
- Primary Goal
   * Build a preprocessing and training pipeline for multiple crypto markets.

- Pipeline can
   * Pull candle data from MongoDB and generate `.npy` arrays.
   * Filter and normalize data before training.
   * Train simple linear models and save `.pt` weights per market.

- Outputs include
   * Array files in `arrays/` and `fullArrays/`.
   * Saved model weights like `BTCUSD-Model.pt`.


# Tech
- Server
    * Python
    * NumPy
    * PyTorch
    * PyMongo
- Client
    * N/A (batch scripts)
- DB
    * MongoDB (geminiCandleData)


# Prerequisites
- Python (3.9+ recommended)
- Local MongoDB with the `geminiCandleData` database
- Python packages
    * `numpy`
    * `pymongo`
    * `torch`


# Run the project
- Clone the repository (if not already cloned)
    * git clone `https://github.com/briggsja8658/Coin-Training-Server.git`
    * cd Coin-Training-Server
- Build arrays
    * python createArrays.py
- Train models
    * python tensor-test.py


# Project structure (top-level)
- `createArrays.py` - pulls candle data and writes `.npy` arrays
- `tensor-test.py` - trains per-market models and saves `.pt` weights
- `arrays/` - generated arrays (current or filtered data)
- `fullArrays/` - full dataset arrays
- `models/` - training artifacts and experiments
- `*.pt` - saved model weights
- `*.npy` - saved array data


# Notes
- Data and logs
    * Candle data is expected in MongoDB at `mongodb://localhost:27017/`
    * The FTX crash window is filtered in `createArrays.py`
- Git
    * Large binary files (`.pt`, `.npy`) are present in the repo
