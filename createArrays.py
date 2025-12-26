import pymongo as Pymongo
import numpy as Numpy
import threading as Threading
import math as Math

#Mongo Connection
mongoClient = Pymongo.MongoClient('mongodb://localhost:27017/')
mongoDB = mongoClient['geminiCandleData']

#get candle data from crypto markets=
markets = [
    "BTCUSD", "ETHUSD", "KNCUSD",
    "BCHUSD", "ZECUSD", "SOLUSD",
    "NMRUSD", "MPLUSD", "LTCUSD",
    "PAXGUSD", "RAREUSD", "LINKUSD"
]

def getCoinData(currentMarket):
    coinData = mongoDB.candledatas.find({"marketType":currentMarket})
    coinCount = mongoDB.candledatas.count_documents({"marketType":currentMarket})
    return coinData, coinCount


#filter out all the min data
def filterByHour(currentCandleData, coinCount, market):
    hourCandles = Numpy.array([])
    currentHourCandles = Numpy.array([ #Setting content was needed for vstack to work
        currentCandleData[0]["openingPrice"],
        currentCandleData[0]["closingPrice"], 
        currentCandleData[0]["highPrice"], 
        currentCandleData[0]["lowPrice"], 
        currentCandleData[0]["tradingVolume"], 
        currentCandleData[0]["maxDelta"]
    ])
    candleCount = coinCount - 1440 #1440 is one day and is being limited so we can use a real target in 24 hours 
    x = 1
    while x < candleCount: #Remove the fxt crash from the data. From nov 7 to jan 16th. This represents when the market recovered
        if(currentCandleData[x]["timeMS"] <= 1667797200000 and currentCandleData[x]["timeMS"] >= 1673845200000):
            currentHourCandles = Numpy.vstack((currentHourCandles, [
                currentCandleData[x]["openingPrice"],
                currentCandleData[x]["closingPrice"], 
                currentCandleData[x]["highPrice"], 
                currentCandleData[x]["lowPrice"], 
                currentCandleData[x]["tradingVolume"], 
                currentCandleData[x]["maxDelta"]
            ]))

        if x % 100 == 0:
            print(f"{x} of {candleCount} in {market}")

        x += 1
    return hourCandles




def threadFunction(market):
    print(f"Starting {market} formating")
    coinData, coinCount = getCoinData(market)
    coinData = filterByHour(coinData, coinCount, market)
    Numpy.save(f'{market}CoinData', coinData)
    



thread1 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[0]})
thread2 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[1]})
thread3 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[2]})
thread4 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[3]})
thread5 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[4]})
thread6 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[5]})
thread7 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[6]})
thread8 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[7]})
thread9 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[8]})
thread10 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[9]})
thread11 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[10]})
thread12 = Threading.Thread(target=threadFunction, kwargs={"market" : markets[11]})

thread1.start()
thread2.start()
thread3.start()
thread4.start()
thread5.start()
thread6.start()
thread7.start()
thread8.start()
thread9.start()
thread10.start()
thread11.start()
thread12.start()

thread1.join()
thread2.join()
thread3.join()
thread4.join()
thread5.join()
thread6.join()
thread7.join()
thread8.join()
thread9.join()
thread10.join()
thread11.join()
thread12.join()

print("All threads are done")
