import sys

import webdataset as wds
import json
import timm
import torch.nn as nn
from torchvision import transforms
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from safetensors.torch import save_file


# use it like this
# python train.py tardigrade

# K data will be in floats
# w ehave to .. reduce preicsion
# float8_e4m3fn thats proablaby plenty
# f32_type = torch.float32
# bf16_type = torch.bfloat16
# e4m3_type = torch.float8_e4m3fn
# e5m2_type = torch.float8_e5m2


#https://timm.fast.ai/training


def preprocess(inputRecordTuple):
    # image, json_bytes = inputRecordTuple
    # metadata = json.loads(json_bytes)
    # for some reoans the wya we di this 
    # the json is alreayd a key value pair dictionary.. so
    # no  it snot bytes
    image, metadata = inputRecordTuple
    # k not sure where transofrms is comgin from her ein the generate dref code. WIll ahve to dig
    # also not sur if i'ms uspoe cxot b eodthisomthig with teimage.
    image = transforms.Compose([
        # transforms.Resize(2048),# t his seme sot do  just he x.. axis
        # intersting it'll run..  with larger iamge snow that i'm praerly likke
        # noramlizing eveyr ihkng
        # um but.. this is thei siz eof themodel
        # let's go bigger
        # too big though and it makes problem
        # it will strethc dimeinso but htas acutlay okaey here
        # Just the candles will be a little taller
        # the real issuei sthe downgrade in total reoslution
        # so we wan tot tyr and go up her if w can
        # transforms.Resize((384, 384)),# t his seme sot do  just he x.. axis
        # nvm ye iadk not resiign at all seemed liekt iw as wkring
        # ub it thi kit was just breaking sooner.
        # bt wi cn see the tnsoe value there..  .01 and 0 they 
        # are very close..
        transforms.Resize((1024, 1024)),# t his seme sot do  just he x.. axis
        # K thei ssue we hser PILToTensor()
        # dont nsomrlaizidkl. i thi ninlsyi hsoud ahve to normaize
        # and that hta may..c aues issues ith elarning
        # but um.. 
        # it alo keep hst like data type size the asme as in thei image 
        # whic hoy'l be fihg itn consotly iof youc ahnge models
        # jsut do.. to Tensor
        # transforms.PILToTensor()# this file fomr at was i thi gsuguested probalby requried
        transforms.ToTensor()# this file fomr at was i thi gsuguested probalby requried
        # note some apel swer  theya rleayd had a tensor
        # they converte dto aniamge ( we alreayd hagve it ias an image )
        # and then they resieze dit and converte dbakc toa tensoer
        # i don thitn we ne do reize..  .allt he iamge shodu be thwes ameize bu tu yeah
        # nayway thgea re mroe ....... transofres. .right
        # K  Image scan be difernet dimensiosn
        # but he max dimentiosn on any axis
        # can texicde the model size
        # and they woud lrpobably idealy b e square idk
        # um the problme is the semoel a ruspe rsmall 
    ])(image)  # your augmentations / ToTensor / Normalize
    
    print('image shape', image.shape)

    # Load the JSON (it's bytes)
    
    # righ tnwo the only fiel dtin ethe json is thie s'up" field, and of course negative means down.
    # it is not limtie dto 1. it can be highre.. if like a 2x happened
    # os it s'not noramlzied. but we I think want theo utptu to be? OR.. 
    # we can keep eveyrything in the same scaling system so
    # if a 2 x was posisble then you'll get a 2x........ as your r uset if the charte look sliek the ideal for htat
    # label = float(metadata["up"])  # e.g. {"value": 0.42}
    # ugh these are 64 bit floats?
    # they go to long if i math.round themn
    # or mayb eh teya re 32 but ahts lik ein torhc speek dhtat sas double
    label = float(metadata["up"])  # e.g. {"value": 0.42}
    # label = label/255  # e.g. {"value": 0.42}
    # k has to bae abyte
    # and if you use tensor converison
    # then it just truncates
     # edti nvem  youc ans et hte daypt atyep to flaotl. 32.. um
     # idk how its.. dyeah
     # proplme i sit ayb et tuncate it it we .. need liek its notmralized.
    

# k their exmaple torch tensors the label
#  mayb ewildl that 
    #return image, label  # or torch.tensor(label)
    # return image, torch.tensor(label, dtype=torch.float32)  # or torch.tensor(label)
    # K nto sure thsi was the issue, coud opssbly have use d the unconverted.. label
    # 
    # kay we nee dto um.. we cant just trucnate the label becua teh albels are 0-1
    # but the image data in theory we can.. truncate.. and stil have meaning ful informaitno
    # TODO k tthis dint work but leaivng hti sher fo rnow
    # return image.byte(), torch.tensor(label, dtype=torch.int64).byte()  # or torch.tensor(label)
    return image, torch.tensor(label) # or torch.tensor(label)
    # return image, label # or torch.tensor(label)
# k, appanrelty this nees to be of byte teyhp si'tm nto sure th oug hif it'll still prserve thep reicison my geus sis not
# Idlelay id conver teht ufkcing model to have more bit sub it'n tsure. hlwot od that
# so id.....idfk setintg to uint 8 fornow
    # return image, label 


# need to be mounted into the docker image as a volum
# make sure your shards are naemd lie kthis.. may aslwle just be ready for alrge datasets
# NTOE tehcially a ../ can be psse deher iet hin gbut... we' rei na dock eriamge....
# as long as you  haven tmoeuned ot her infomratino in the iamge it hsoud beifne
#  yah if not claedr bty wyou nee dto mout yoru datset at this direcotry.. wit thename being set as
# dataset_name and withi a nested dir contiangni the shards
dataset_name=sys.argv[1]
# problem is the  shared naem parame looks iek  yeah
# so uh hyeah
# shards_path=t"/datasets/{dataset_name}/shards/shard-{000000..000999}.tar"
# TODO agian shodu probaalby snaitize this but we are ru nning indocker.. 
# okay we nca tacutlay lol us ethis high nubmer if ther eis onlyonje hsard
 #it auto incrmetne dtyrign to fgind the nex tone so.. yeah
# shards_path= "/datasets/" + dataset_name + "/shards/shard-{000000..000999}.tar"
shards_path= "/datasets/" + dataset_name + "/shards/shard-000000.tar"
trained_model_path= "/datasets/" + dataset_name + "/trained_model" # todo waht ext?

# todo l imti this to 75% of the data
# leaving 25% fo ra valdiation_dataset
training_dataset = (
    wds.WebDataset(shards_path)  # or a list of tars
    .shuffle(1000)                    # good shuffling
    # doetn seme tthat you nee dot batch here.. you just bathc iht eh dat laoade rmabye
    #.batched(32) # this probaly has to mathc the dat aloader..
    .decode("pil")                    # decodes png → PIL image
    .to_tuple("png", "json")          # groups image + json
    # they use  a map tuple whic hithi take sht output of the firs tas intput  for hte seoncd
    # not sure. um... i thi thie osne work sthough asl ong as wer rutn at uple
    .map(preprocess)                  # your custom function
    # yeah i'm tnosure  we nee dot cache fo rthits um..  but  yeah idk
    # isf os we nee dot cahc into a ran md is kwhic his wha ohel ntoh er issue
    # doenst wokr with.. docke rnw iwht hetay iahve it setup and uueya hah
    # uh. idk  not sure htyt hise use a disk at all fanrklky but it looks lie tiod oes
    # mayb etrhat jsut a cache key ..
    # .cache("/tmp/cache")
)
# TODO hav ea valdiation_dataset that is the remaingni 25%


for image, label in training_dataset:
    print(image.shape, label)
    
# print(timm.list_models('*'))    # EDIT has to be.. written otu um yeah icdk
##
# SMall simple regression , numeric, single class output ( up or down , and confidence as magintude toward each )
#  so one calss
# not pre traine but we are baisng ge otno a neurla network  layhering and neruont coun.t.ec config.. so .. tha tis the vit_small_patch16_224 recommended by grok but we 
# can  looka t asom alternatives
#    
# model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=1) 
# model = timm.create_model('resnet34', pretrained=False, num_classes=1) 
# model = timm.create_model('resnet18', pretrained=False, num_classes=1) 
# model = timm.create_model('vit_small_patch32_384', pretrained=False, num_classes=1) 
# k this is running now.. and lets me use any.. resoution
# number is layer si think
model = timm.create_model('resnet200', pretrained=False, num_classes=1) 


# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = model.to(device)
# training_dataset = training_dataset.to(device)


# Dont ful uy unedserand this bu itt elst sme chagne the.. 
# size. i think
# x     = torch.randn(1, 3, 2473, 1276)
# model(x).shape

# idk why .. this i.. nees to be set to this but htis wiha the target is
# and it comalins
# nvm this os ethiog else
# torch.Size([2, 1])# num classes is 1 it sthe seoncdd apram w jsut hapepnt ohav eonelyoen class

# THen we do soethig lie this
# we'll figure outi tou
# # idelaly we can pre hsare djsut put all the images int eh deir and it'll rpe -sahred..
# htoug hii mtnos ure. an t to have masive nuber osf image sint ehre. .so it amyb e good to just manually
# like share donc ie have enou gh iamges , with liek an offset.. set to hte highst hsard i've drcreate htusf ar.
# no idea on batch size or num workers
# i gues sthats  just hcukn fo ahow aty toe prces ast atie mso hob ighhte ifels asre how mcuh vram
# we are fine iwth..  this exmpale avluke but we'll be having only one
#.... batch got horugh beuca se have fewer than this manyr ecrods at hte moment
# edi tokay it hin  workes are like .. gpus..? not sure lmax fo rhits shsytem recommended was .. 2
# settin got.. 1
# but exmalpe ahd iseset to 4
# K batch size.. adds.. it curseword swith somethign so.. dont just ranodmlyc hange it
# nvm it jsut reduc the n ubme rof records bien gporeseesd each tiem
# ther for reuc the cout ithis erro ie was tyig but tyhs. eyahy nto.. .. the isuse
# may ahve to do with  liek how mcuh ram in your gpu or  whtaev erirtght
training_loader = DataLoader(training_dataset, batch_size=32, num_workers=1)
# TODO once i have neoughd ata, uleave 25% of it for validation
 # that is i thi nwhat most.. other sdo
 
 # TOD Ouse a differnet dataset for validation
# nto seu this  will even work.. or do antyhig waithotu that..
# for nwo just re-using the training dataset
# validation_loader = DataLoader(validation_dataset, batch_size=32, num_workers=4)

validation_loader = DataLoader(training_dataset, batch_size=32, num_workers=1)

# NOTe if runn gin this withotu a custom  adiditnal wrapping layer
# python train.py --data-dir /path/to/imagenet-w21-wds/ --dataset wds/ --val-split '' --num-classes 21842

#K this i smayb ea better.. refernc fo roing it thiw ayt i' doign it here.. 
#using pytorch
#https://timm.fast.ai/ 
# This hsodu let me fine tune.. but i'd nee dot knwo hwaot to fine tuen .. toher modoel tyeps
# ImageDataLoaders
# this is the acutll. scip rhtey use which ambyh e clsoer
# https://github.com/rwightman/timm/blob/main/train.py
# go to line 502
# i nee darg sfo rhat..  batch size.. the ataset i'll pass in
# and hytea inee od this tpart .. engo htos akwead
# t see how to like..  other iwes
# i wolnt be able to sovle hdre problem or ubidl ont he nowe.dge 
# k the model itself will .. train
# but there is lots .. more.. that neesd to be done
# i thin wha twe acutalyk wan tod o is use their train.py
# but i need to understand how to passin the dataset.
# datests ar eliste dhre https://github.com/rwightman/timm/tree/main liekt heo ne matentieon daobe.
# vit_small_patch16_rope_224.naver_in1k not surie  fi nee dh at dot
# so wha twas being desirbe iw slie how to ..   idk
# Ithin iw nat omanualyc all train bit its reallyh ahrd to  rever sengiener form their , needing to be far more general purpose.. trainign sciprt
# with dozens of aprameters.....  what i need fo this specific narrow use cased
# Training workflwo here https://deepwiki.com/spawner1145/timm-cv/4.1-training-script
#
# python train.py --config_name example_swin_config.py --config_class_name ExampleSwinConfig --run_name swin_experiment
#
# https://www.codegenes.net/blog/pytorch-webdataset/
#
# # k making more sen sentowe.. ther nrtgasn fomr sdocm edfom tor ch visin stheya renot a tim thign aht shwy
# timd idnd tkdn owti sbien guse do trnaosfm teh data nas deya hteyare uisn ga ..  yeah
# #
#
# k form ther we run a standard pytorch trianign gloop
# Quick Start SummaryPrepare your data into WebDataset tar shards (image + matching .json with {"value": -0.75} or whatever field you choose).
# timm model with num_classes=1, pretrained=False.
# WebDataset + transforms → DataLoader.
# Standard PyTorch training loop (MSE loss). so i thi nwe want otlok at pytorch for htat
# keythe ay  ae s seeing stuf tha thea bene menteiond

#
# loss_fn = nn.BCELoss()  # binary cross entropy
# not sure we have tno normalize th data.
# um....  eyah dik
# thers' a valdiation loader though.
# um 
# do i nte eddht at or can it  just kidn of vadiat eaginas thet ttrinagi nset idk we'l lse
# i suppose i coudl tkae liek 25% of my data s validaiton it hinkt ahts what peoie ldo
# liek the last parititon
# um for nowi 'm goign toi valdiate aignast trianing though
# but i'm tno scle aon hoth hwo y0ou join the data loader
# to the data set i already craeted.
# Jdeuss the  cursewordgin osducr cod elcik handle o thspaist reatarded.
# wom cursewordgin ret ard wotte thi psage.
# mabyh emapl of a custom model btw?
# look siek it
# has an init and a forward .. um..  ads a c onv a pol  sdo eos melaner. idk

loss_fn = nn.MSELoss()  # mse loss was suggested.
optimizer = optim.AdamW(model.parameters(), lr=0.001)

# becuase um
# it need sot match the output dimensions of thei mage data
# and the labe ar etheons lie that we have the most contorl voer 
# and the otuptu of thie is proetty mchyu gboing ot b edetemrien dby the loss
# un and eval calcs irght


### code that in ee dto understand  this better


def train_one_epoch():
    current_loss = 0.
    avg_loss = 0.
    iteration_count = 0

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
        # Every data instance is an input + label pair
        inputs, labels = data

        # Zero your gradients for every batch!
        optimizer.zero_grad()



        # RUns the model but for osmffaposdif sadufing bullshti cursewording reaosn
        #     it's  finding some fujkdcign float somehaere

        # Make predictions for this batch
        # ugh 
        # inputs = inputs.to(device)
        # inputs = inputs.byte()
        outputs = model(inputs)

        # Compute the loss and its gradients
        # so this is  "input" "target" what we expect to.. get fo rthem
        # losos is myube how inaccurat ewe are
        # we've runt eh model agaisn teintputs and go tht eruslt
        # we are kingd o frakin git and base odn lthe loss.. regressing..etc
        # 
        # BTW i tihnk the "to devide" is so ti jsus cale sth epriciotn o thatve ryour dveic can hold.
        # not sure bu tyeah
        # um not .. ciritcla in thicase
        # anywa so  the target
        # the labels have 2 it's jsut a a row of an array 1 d matirx
        # thei nputs compare dot those are. t.he  evlauted iptus so the otuptu really
        # um thats a 2d array..
        # i"m nto entirely sure as to why
        # they are single inputs.. but we got outputs
        # in .. yeah
        # model shape is wrong? 
        print("This is the shape of the input image tensor",inputs.shape)
        print("This is the shape of output the result of evaluating:",outputs.shape)
        print("This is the shape of the target the output will be evaluted against ( should match output ) :",labels.shape)
        # K so
        # this helped thei nptu size is 2 set s of 3 channel si Think of x and y pixels
        # um but that image data ll gets reduced
        # and you en dup with 2 x 1
        # but those are 1.. 
        # so we need to flatten them to match thelabels
        # I thin wke want to squeeze
        # or we can pad.. liek add another layer to hte labels
        # whic hi.. idk
        # though we are in a loop here so we dont want to l ie
        # do thei unsqueeze(1) more than onc eotn lables
        # this seem sto nto work
        #   EDI TNOT htei suse i sihvae ot duplicate i twbeuca e do thie ame thign in veriidcation
        # outputs = outputs.squeeze()
        # edit we hav eto do it int eh loop
        # beucase.. we are . yeah iteraing
        # so
        # actualy ti's.. odd that we 
        # have any dimenisonality here
        # it shoudl be just the image data ad at enors and the um
        # single label so this acutaly seems............. wrong idk
        labels = labels.unsqueeze(1)
        print("This is the shape of the target the output will be evaluted against ( should match output ) :",labels.shape)
        
        loss = loss_fn(outputs, labels)

        loss.backward()

        optimizer.step()

        current_loss += loss.item()


        # Not actualy used rn , dataset isn't large neough
        # TODO thse nubmers hsouldnt' be arbitarry if we are ogin got use them
#         if i % 1000 == 999:
#             # make the result an average
#             # of the 1,000 images rather than the most recent
#             # it doesn't do that until you have large counts
#             # not sure we need this
#             result = running_loss / 1000
#             running_loss = 0.
         # starts at zero.. technicaly we'v eitreated once at this point.
         # Idk coudl have starte dat one .. this made more sense
         # now  we can take an average every "n" images
         # not sure tehat makes sense
         # um  and for small datasets even less so
         # For large datsaets maybe forgetting some older, now outlier n umbers
         # may be useful, but honestly just training more data will de-weight them
        iteration_count += 1
        avg_loss = current_loss / iteration_count


    return avg_loss
### end
  
# i se eit doin gthe treiang istuff.. teh backporpagate thats what blakcored mes
# and then update sthe learnign weights.
# now how manyt iem sdo we ephoc

# so that sone wpoic we nee dto train for 5 epics. 5 iterations it seem son the same data


# 

### begin code that in ee dto understand and write  in my own.. .... 
  # TODO Mkae usre we squahs all thsi otu before pushing this up to armoete
# Initializing in a separate cell so we can easily add more epochs to the same run
# timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
# writer = SummaryWriter('runs_of_the_model_{}'.format(timestamp))
epoch_number = 0

# yeah let sjust do 1.. 
# it' sntoe ven .. workbt os etoh igs.. causin git to 
# idk do somethi gdiffernet i htinkg
# um  yeah 1 though for now
# just to see if we can actualy take the model and run it on an image.
# may nee danother pythogn scirp to load the model and just.. run it
# take theoutput and print it
# EPOCHS = 5
# k we do nee mdor epeic sbu w ecna save to the ame fiele
# the point is jsut hat we only save
# if we acutally got .. a better gradietn orloss or ahtever"
# but oo mcufoi ot his will over fit he model
# we need more data
# still can be hihger htan 1or yowu il be way udner fit.
# loss is descent? detla from "ground truth" the annotated actual values?
# EPOCHS = 5
EPOCHS = 10

# Idk  why this is some.. good starting number
best_vloss = 1_000_000.

for epoch in range(EPOCHS):
    print('EPOCH {}:'.format(epoch_number + 1))

    # Make sure gradient tracking is on, and do a pass over the data
    # we can opsosibly get awya tiht jsut running one train
    # Id. idk nto nt sure how..  this works
    #
    model.train(True)
    
    # tod o restore if we wnt ot uswe thier.. writer
    # avg_loss = train_one_epoch(epoch_number, writer)
    avg_loss_for_current_epoch = train_one_epoch()
    


    # TODO =====================
        # resotre the validation stuff once we.. have it
        # for nwo just. .hoep it works an dmanualyvaldiate
      
    running_vloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population
    # statistics for batch normalization.
    model.eval()


    # Disable gradient computation and reduce memory consumption.
    # okay so here we just eval tagaisnt he model to see if it matdches?
    with torch.no_grad():
        for i, vdata in enumerate(validation_loader):
            vinputs, vlabels = vdata
            voutputs = model(vinputs)
            # k dind t realize this but this ibsacialy a copy and paste of the
            # train_one_epic
            # well liek 50% of tha method righ tos
            # like fisx that
            # copy and pastying my debug logign here
            print("This is the shape of the input image tensor",vinputs.shape)
            print("This is the shape of output the result of evaluating:",voutputs.shape)
            print("This is the shape of the target the output will be evaluted against ( should *now* match output ) :",vlabels.shape)
            # K so
            # this helped thei nptu size is 2 set s of 3 channel si Think of x and y pixels
            # um but that image data ll gets reduced
            # and you en dup with 2 x 1
            # but those are 1.. 
            # so we need to flatten them to match thelabels
            # I thin wke want to squeeze
            # or we can pad.. liek add another layer to hte labels
            # whic hi.. idk
            # though we are in a loop here so we dont want to l ie
            # do thei unsqueeze(1) more than onc eotn lables
            # this seem sto nto work
            #   EDI TNOT htei suse i sihvae ot duplicate i twbeuca e do thie ame thign in veriidcation
            # outputs = outputs.squeeze()
            # edit we hav eto do it int eh loop
            # beucase.. we are . yeah iteraing
            # so
            # actualy ti's.. odd that we 
            # have any dimenisonality here
            # it shoudl be just the image data ad at enors and the um
            # single label so this acutaly seems............. wrong idk
            vlabels = vlabels.unsqueeze(1)
            print("This is the shape of the target the output will be evaluted against ( should *now* match output ) :",vlabels.shape)
            vloss = loss_fn(voutputs, vlabels)
            running_vloss += vloss

    avg_vloss_for_current_epoch = running_vloss / (i + 1) # again this is all duplicated.. fix that..
    # print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

    # Log the running loss averaged per batch
    # for both training and validation
    # writer.add_scalars('Training vs. Validation Loss',
    #                 { 'Training' : avg_loss, 'Validation' : avg_vloss },
    #                 epoch_number + 1)
    # writer.flush()

    # Track best performance, and save the model's state
    #      ====================== OOOOOOOO k okay so  baiscallyh we are running and 
    #      over wreitihgn eth model if we got .. better "avg loss"
    #       
    if avg_loss_for_current_epoch < best_vloss:
        best_vloss = avg_vloss_for_current_epoch
        # we are ony going ot use the best on anyway 
        # um i se enor ason to sav ethoe ther chekc points
        #   adn improtly we nee odne asy to find model thatyou cn apss to infer.py
        # always just save it as "trained_model"
        # model_path = 'model_{}_{}'.format(timestamp, epoch_number)
        # torch.save(model.state_dict(), trained_model_path)
        # save thwe hwole model.. 
        # beuca ie have otkeno wlie type to desieralze it into if i use jsut hte
        # dicitonary save
        torch.save(model, trained_model_path)
        # also save in safetensors format for usage
        # with other like common ai model.. aggregators
        # if inerrign here in pythogn we'll want the model saves as in the aobve torch.save call
        save_file(model.state_dict(), "model.safetensors")

    epoch_number += 1
### end code that in ee dto understand and write  in my own.. .... 

