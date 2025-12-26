import torch as Torch
import numpy as Numpy
import threading as Threading


#Model
class LinModel(Torch.nn.Module):
    def __init__(self, processDevice):
        super(LinModel, self).__init__()
        self._fc1 = Torch.nn.Linear(6, 12).to(processDevice) # 7 inputs, 128 out
        self._optimizerFC1 = Torch.optim.SGD(self._fc1.parameters(), lr=0.001) 
        self._fc2 = Torch.nn.Linear(12, 1).to(processDevice) # 7 inputs, 128 out
        self._optimizerFC2 = Torch.optim.SGD(self._fc1.parameters(), lr=0.001) 
    
    def forward(self, x):
        out = self._fc1(x)
        out = self._fc2(out)
        return out
    
    def backward(self, tensorObject):
        tensorObject.backward(retain_graph=True)
        

    
def determineProcessingDevice():
    #Determine Device
    if Torch.cuda.is_available() == True:
        print(f"GPU found : {Torch.cuda.is_available()}")
        Torch.cuda.set_device("cuda:0")
        return Torch.device("cuda:0")
    else:
        print(f"CPU only")
        return Torch.device("cpu:0")
    #return Torch.device("cpu:0")


def normlizeData(currentCoinData, processDevice):
    coinMean = currentCoinData.mean(dim=0)
    coinSTD = currentCoinData.std(dim=0)
    normlizedCoinData = Torch.nn.functional.normalize(currentCoinData, p=6, dim=0).to(processDevice)
    return normlizedCoinData, coinMean, coinSTD


def findTrainingTarget(coinData, currentIndex, coinLen, processDevice, hours):
    #Map of array
    #0 = timeMS
    #1 = openingPrice
    #2 = closingPrice
    #3 = highPrice
    #4 = lowPrice
    #5 = tradingVolume
    #6 = maxDelta 

    
    target = coinData[currentIndex + hours][2]
    target = Torch.tensor(
        [target],
        dtype=Torch.float32,
        device=processDevice, 
        requires_grad=True
    )     
    return target


def denormlizeData(rawPreditction, coinMean, coinSTD):
    prediction = rawPreditction * (coinMean + coinSTD)
    return prediction


def loss(prediction, target):
    mseLoss = Torch.nn.MSELoss()
    currentLoss = mseLoss(prediction, target)
    return currentLoss
    # print(f"Prediction: {prediction.item()} | Target : {target.item()}")
    # print(f"loss value : {((prediction.item() - target.item())**2)}")
    # return Torch.tensor(
    #     [((prediction.item() - target.item())**2)],
    #     dtype=Torch.float32,
    #     device=processDevice
    # )



#get candle data from crypto markets
markets = [
    "BTCUSD", "ETHUSD", "KNCUSD",
    "BCHUSD", "ZECUSD", "SOLUSD",
    "NMRUSD", "MPLUSD", "LTCUSD",
    "PAXGUSD", "RAREUSD", "LINKUSD"
]
hours = 24 #Range for data segment 
processDevice = determineProcessingDevice()


def trainModel(market, processDevice, hours):
    print(f"Starting {market} training")

    # Instantiate the model
    coinModel = LinModel(processDevice)

    #Find and filter coin data
    coinModel._optimizerFC1.zero_grad()
    coinModel._optimizerFC2.zero_grad()
    # coinModel._optimizerFC3.zero_grad()

    #Paramaters
    coinData = Numpy.load(f'./fullArrays/{market}CoinData.npy')
    coinLen = len(coinData) - 26
    x = 0
    while x < coinLen:
        target = findTrainingTarget(coinData, x, coinLen, processDevice, hours)
        currentCoinData = Torch.tensor(
            coinData[x], 
            dtype=Torch.float32, 
            device=processDevice, 
            requires_grad=True
        ) #Tensor object is required for Pytorch
        
        currentCoinData, coinMean, coinSTD = normlizeData(currentCoinData, processDevice) 

        #Train the model
        epochs = 1000
        for epoch in range(epochs):
            
            tensorObject = coinModel.forward(currentCoinData)
            #tensorObject = denormlizeData(tensorObject, coinMean, coinSTD)
            #prediction = tensorObject.mean().item()
            #prediction = tensorObject.item()
            currentLoss = loss(tensorObject, target)
            currentLoss.backward(retain_graph=True)

            # Back propigate and optimize
            #coinModel._optimizerFC1.step()
            #coinModel._optimizerFC2.step()
            # coinModel._optimizerFC3.step()

            #Print progress
            # Print the learned parameters
            if epoch % 1000 == 0:
                if market == "BTCUSD":
                    if target.item() != tensorObject.mean():
                        print(f"\n\n{x} of {coinLen}\nMarket: {market}\nTraget: {target.item()}\nPrediction: {tensorObject.mean()}\nLoss: {currentLoss.item()}\nPercent Off: {((tensorObject.mean()-target.item())/target.item())*100}")
                    # elif target.item() < tensorObject.item():
                    #     print(f"\n\n{x} of {coinLen}\nMarket: {market}\nTraget: {target.item()}\nPrediction: {tensorObject.item()}\nLoss: {currentLoss.item()}\nPercent Off: {((((tensorObject.item()-target.item())/target.item())-1)*-1)*100}")
                    else:
                        print(f"\n\n{x} of {coinLen}\nMarket: {market}\nTraget: {target.item()}\nPrediction: {tensorObject.item()}\nLoss: {currentLoss.item()}\nPercent Off: {0}")


        x += 1
    Torch.save(coinModel.state_dict(), f'{market}-Model.pt')

 #Map of array
    #0 = timeMS
    #1 = openingPrice
    #2 = closingPrice
    #3 = highPrice
    #4 = lowPrice
    #5 = tradingVolume
    #6 = maxDelta 


thread1 = Threading.Thread(target=trainModel, kwargs={"market" : markets[0], "processDevice":processDevice, "hours":hours})
thread2 = Threading.Thread(target=trainModel, kwargs={"market" : markets[1], "processDevice":processDevice, "hours":hours})
thread3 = Threading.Thread(target=trainModel, kwargs={"market" : markets[2], "processDevice":processDevice, "hours":hours})
thread4 = Threading.Thread(target=trainModel, kwargs={"market" : markets[3], "processDevice":processDevice, "hours":hours})
thread5 = Threading.Thread(target=trainModel, kwargs={"market" : markets[4], "processDevice":processDevice, "hours":hours})
thread6 = Threading.Thread(target=trainModel, kwargs={"market" : markets[5], "processDevice":processDevice, "hours":hours})
thread7 = Threading.Thread(target=trainModel, kwargs={"market" : markets[6], "processDevice":processDevice, "hours":hours})
thread8 = Threading.Thread(target=trainModel, kwargs={"market" : markets[7], "processDevice":processDevice, "hours":hours})
thread9 = Threading.Thread(target=trainModel, kwargs={"market" : markets[8], "processDevice":processDevice, "hours":hours})
thread10 = Threading.Thread(target=trainModel, kwargs={"market" : markets[9], "processDevice":processDevice, "hours":hours})
thread11 = Threading.Thread(target=trainModel, kwargs={"market" : markets[10], "processDevice":processDevice, "hours":hours})
thread12 = Threading.Thread(target=trainModel, kwargs={"market" : markets[11], "processDevice":processDevice, "hours":hours})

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