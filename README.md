# NN Simple Image To Numeric Regression Trainer

docker build -t %something%/%sub%:v0 .

Docker run -v %path to a working directory with sharded webdataset for model%:/datasets/%model name% %something%/%sub%:v0


cd /datasets

python train.py %model name%

NOTE: this produces whole torch model as "trained_model"
  and model state only as "model.safetensors" ( the latter is untested )
  
Then copy an image into 
  %path to a working directory with sharded webdataset for model%
  TODO: create a script that handles this, by taking an image
     as a parameter, and copying it into a mounted working directory
     for the docker run, as another parameter ( first arg probably )
     and copies the file to the working dir, maybe copies the shards in
     and runs the docker image mounting that working dir as a volume
     and then exits once inference is done, and ideally writes inference
     out and can handle multiple images, which is not currently true.
      Ideally we can iterate ona batch of images
      
      THOUGh longer term, it'd be nice if it can just monitor a directory
      and infer whenever images are there.. then you could capture data
      at some interval, write it to that location or upload it to a service
      hosted by the docker image and get your inference response. 
      That could be used to embed the inference into an app as long as it can 
      capture a screenshot of a work area in the standard size and shape
      that is needed for the trained model.
      
      This would also be something we do for train so just pas in 
      the path to your shards container, into a script, it gets
      mounted into the docker context and trained and the output written
      to that same working dir and then that can be copied to some other
      location on disk if you like or left int he working dir
      
      WOuld also be nice to create an online UI to let a service in the docker
      env , manage creating, editing, or allocating a simple web dataset
      
      Then you can just run the image, give it a work directory,
      open up the web ui, and then you have a train and infer tab
      on train select your shard and update the model for it
      on infer select the model, upload a batch of images or single image
      and hit infer, all with a rest API that can be called with some simple creds
      or an auth token or something, to do this from some kind of non ai related app
      to embed some ai inference an/dor real time training.  Datasets
      could be patched/updated in real time as new data comes in, and inferred against
      also in real time.
      
      And ideally you can use it just as a web dataset constructor, so
      you can just  manage your dataset and download the latest version.
      

python infer.py %model name% test-input-image.png

NOTE: This consumes the trained_model and so that must be generated first