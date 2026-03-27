import sys

# dont suse PIL it's problematic, unless
# we ge tot ea potin wehr we udnerstand whytis borken tnought fi xti but eyhah
# i mena the isuse is ti keeps the image data kidn of as sis but we
# want eveyrigk of noiaw te altleast..  like.. veyr tensor friendly
# use torch vision sintead
from PIL import Image
# from torchvision.io import read_image
import torchvision.transforms as transforms
import torch
import torchvision.models as models


# use it like this ( after making sure to drop your test image int eh dataset folder being mounted )
# python train.py tardigrade test-image.png


# need to be mounted into the docker image as a volum
# make sure your shards are naemd lie kthis.. may aslwle just be ready for alrge datasets
# NTOE tehcially a ../ can be psse deher iet hin gbut... we' rei na dock eriamge....
# as long as you  haven tmoeuned ot her infomratino in the iamge it hsoud beifne
#  yah if not claedr bty wyou nee dto mout yoru datset at this direcotry.. wit thename being set as
# dataset_name and withi a nested dir contiangni the shards
dataset_name=sys.argv[1]
image_file_name=sys.argv[2]
# problem is the  shared naem parame looks iek  yeah
# so uh hyeah
# shards_path=t"/datasets/{dataset_name}/shards/shard-{000000..000999}.tar"
# TODO agian shodu probaalby snaitize this but we are ru nning indocker.. 
# okay we nca tacutlay lol us ethis high nubmer if ther eis onlyonje hsard
 #it auto incrmetne dtyrign to fgind the nex tone so.. yeah
# shards_path= "/datasets/" + dataset_name + "/shards/shard-{000000..000999}.tar"
shards_path= "/datasets/" + dataset_name + "/shards/shard-000000.tar"
trained_model_path= "/datasets/" + dataset_name + "/trained_model" # todo waht ext?
# For nwo this has to bei nteh same mounted volume dir so in the dataset folder
# um but ideall this can be.. somethign.. some how
# jit moutne dor made accessible to the docker amge so  yeah.
# prett usr ehter  awyt odot hat
#  s it can be antying onthe outsid eof docker file system
# and yocua n run  docker passing inteh fie
# Idk
# may nee da scip rthtya wtil copyt ahtdir into the mounte dvoluem and then spit bakcout the score
image_path = "/datasets/" + dataset_name + "/" + image_file_name

# see ntope above .. the PIL librareis are .. problematic
# beuca ethey keep the image data 100% as iss
# we ned them ore tenswor freindly, for nwo at least
image = Image.open(image_path)
# else you get um... 4 chanels for osmeo reson teh web deataset laoder is doing this..  it odeh ave decoe
# fucntis o it. is some hwo. handling.. the png conversion to rgb by defautl
# i'd aimgaint eh ai don stneed to see trnasparencye .. it can jsut se eti as no data
# only reaosn to have trnasprencey its ti put somethign bey ind the image irght so yeah
image = image.convert("RGB")
# nvm it ssitll got he same shape
# image = read_image(image_path)
# print('shape', image.shape)

# TODO we need um the ame.. configurat ion for resouze that we are uisng
# wehen traing
# i'm going ot se ief i can NOT do that
# but for now
# intersdtin gnormalize ther we are not.. dogin to dot hat
# 
transform = transforms.Compose([
    # k but because we laoe dit athatawy
    #... 
    # transforms.ToPILImage(),
    # TODO nee dso tmathc hat wea re terinign with
    # and tha tdpend os the model
    transforms.Resize((1024, 1024)),  # Resize the image to 224x224
    transforms.ToTensor(),  # Convert the image to a tensor
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize the image
])

input_tensor = transform(image)

# Add an extra batch dimension since PyTorch models expect a batch of images
# odd
input_batch = input_tensor.unsqueeze(0)

# Load a pre - trained ResNet18 model 
 # k but nee sot bout model
 # intersing thougif everan ed to just clasisfy soemthg classify tet
 # stuff liek that.. coud suet hse model fo reit
   # but pwoed problay pusl somtehi ogut of.. comphy ui fo rhta
# model = models.resnet18(pretrained=True)
# k if you .. ave jsut the dictionary tstate then.. yeah it.. doesnt
# work .. right.
# oh  ther sway to make this owrk righgty
# i guesfs for infernce you wonlwya the state tictionary
# model = torch.load(trained_model_path)
# weiawnt o ye shit eis ie syou ahve ot knwo the fukc gimodel class i
# how the fukc are youpspose do knot hat?
# model.load_state_dict(torch.load(trained_model_path))
model = torch.load(trained_model_path)

# print('what is model?:', model)    
# have to deref it ther is othe rinfomration here.

# TODO we shoudl be doing this during taining too
#   it was done in severl examples
# but i.. wans tsure hat it was for
# its to acutlay run this.. on the gpu.. I think other iwse it just alwayhs
# will train in cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_batch = input_batch.to(device)
model.to(device)

model.eval()



with torch.no_grad():
    output = model(input_batch)
    # the inference engine is expecting to yeah run a bunch of  these in a batch right
    #  which is why we needed to unsqueeze
    # bt widk why unsquezez 0 does the ame thign usnqueez e1
    # was uspeod to do.
    # maybe beucase 1 is tkaing ana rleady 1 item tensor enad mkaign it 2
    # z0 ist ai ga non tensor and. makgin it1. idk
    # anyway it sa tensor os youy avhe to deref it
    the_actual_result_as_a_tensor, predicted_class_is_meaningless_for_single_class_regression = torch.max(output.data, 1)

# of course we have only one class o we get a score fo the class? 
# mayb ewe ant the firs tvaleu to get the score
# yeah dont.. we are lcasisgyinv evyering along one ... single .. delta of informaitn
# one clas sand it jsutj the magnitude to whic hit fits into that class.
# print('Predicted class:', predicted_class_is_meaningless_for_single_class_regression.item())    
# OKay note
# 
# keep in mind you are starting with a randomly populate dbase model
# or posisbly jsut black or grays cale or soethign
# so um these.. evne when we get lots of data
# aren't going to be exactly the input numbers.
# and we may nee dto run more.l. of the.. epocs
# th vlaidato rwa sjsut ot etll us
# if we awer gettin gclsoe i thinkg. um.. or if we had gotten furthe away
# and if we had gotten furthe away
# we stoppped trianing
# so ium i thi nwe dow ant to keep loopi9ng epocs
print('idk what goes here:', the_actual_result_as_a_tensor.item())    