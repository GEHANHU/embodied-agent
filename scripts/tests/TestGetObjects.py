'''
测试某些想法用的文件夹
'''
from RHEP.env_utils import get_objects

hab_action_types = [
    'navigate to the ',
    'pick up the ',
    'open the ',
    'close the ',
    'place at the '
]

alfred_action_types = [
    "find a ",
    "pick up the ",
    "put down the object in hand",
    "drop the object in hand",
    "open the ",
    "close the ",
    "turn on the ",
    "turn off the ",
    "slice the "
]

alfred_actions = ['find a Cart', 'find a Potato', 'find a Faucet', 'find a Ottoman', 'find a CoffeeMachine', 'find a Candle', 'find a CD', 'find a Pan', 'find a Watch', 'find a HandTowel', 'find a SprayBottle', 'find a BaseballBat', 'find a CellPhone', 'find a Kettle', 'find a Mug', 'find a StoveBurner', 'find a Bowl', 'find a Toilet', 'find a DiningTable', 'find a Spoon', 'find a TissueBox', 'find a Shelf', 'find a Apple', 'find a TennisRacket', 'find a SoapBar', 'find a Cloth', 'find a Plunger', 'find a FloorLamp', 'find a ToiletPaperHanger', 'find a CoffeeTable', 'find a Spatula', 'find a Plate', 'find a Bed', 'find a Glassbottle', 'find a Knife', 'find a Tomato', 'find a ButterKnife', 'find a Dresser', 'find a oven', 'find a CounterTop', 'find a GarbageCan', 'find a WateringCan', 'find a Vase', 'find a ArmChair', 'find a Safe', 'find a KeyChain', 'find a Pot', 'find a Pen', 'find a Cabinet', 'find a Desk', 'find a Newspaper', 'find a Drawer', 'find a Sofa', 'find a Bread', 'find a Book', 'find a Lettuce', 'find a CreditCard', 'find a AlarmClock', 'find a ToiletPaper', 'find a SideTable', 'find a Fork', 'find a Box', 'find a Egg', 'find a DeskLamp', 'find a Ladle', 'find a WineBottle', 'find a Pencil', 'find a Laptop', 'find a RemoteControl', 'find a BasketBall', 'find a DishSponge', 'find a Cup', 'find a SaltShaker', 'find a PepperShaker', 'find a Pillow', 'find a Bathtub', 'find a SoapBottle', 'find a Statue', 'find a Fridge', 'find a Sink', 'pick up the KeyChain', 'pick up the Potato', 'pick up the Pot', 'pick up the Pen', 'pick up the Candle', 'pick up the CD', 'pick up the Pan', 'pick up the Watch', 'pick up the Newspaper', 'pick up the HandTowel', 'pick up the SprayBottle', 'pick up the BaseballBat', 'pick up the Bread', 'pick up the CellPhone', 'pick up the Book', 'pick up the Lettuce', 'pick up the CreditCard', 'pick up the Mug', 'pick up the AlarmClock', 'pick up the Kettle', 'pick up the ToiletPaper', 'pick up the Bowl', 'pick up the Fork', 'pick up the Box', 'pick up the Egg', 'pick up the Spoon', 'pick up the TissueBox', 'pick up the Apple', 'pick up the TennisRacket', 'pick up the Ladle', 'pick up the WineBottle', 'pick up the Cloth', 'pick up the Plunger', 'pick up the SoapBar', 'pick up the Pencil', 'pick up the Laptop', 'pick up the RemoteControl', 'pick up the BasketBall', 'pick up the DishSponge', 'pick up the Cup', 'pick up the Spatula', 'pick up the SaltShaker', 'pick up the Plate', 'pick up the PepperShaker', 'pick up the Pillow', 'pick up the Glassbottle', 'pick up the SoapBottle', 'pick up the Knife', 'pick up the Statue', 'pick up the Tomato', 'pick up the ButterKnife', 'pick up the WateringCan', 'pick up the Vase', 'put down the object in hand', 'drop the object in hand', 'open the Safe', 'close the Safe', 'open the Laptop', 'close the Laptop', 'open the Fridge', 'close the Fridge', 'open the Box', 'close the Box', 'open the oven', 'close the oven', 'open the Cabinet', 'close the Cabinet', 'open the Drawer', 'close the Drawer', 'turn on the oven', 'turn off the oven', 'turn on the DeskLamp', 'turn off the DeskLamp', 'turn on the FloorLamp', 'turn off the FloorLamp', 'turn on the Faucet', 'turn off the Faucet', 'slice the Potato', 'slice the Lettuce', 'slice the Tomato', 'slice the Apple', 'slice the Bread', 'find a Bowl_2', 'find a Cabinet_2', 'find a CounterTop_2', 'find a CounterTop_3', 'find a Cup_2', 'find a Drawer_2', 'find a Drawer_3', 'find a Drawer_4', 'find a Drawer_5', 'find a Drawer_6', 'find a Mug_2', 'find a Mug_3', 'find a Plate_2', 'find a Plate_3', 'find a Pot_2', 'find a StoveBurner_2', 'find a StoveBurner_3', 'find a StoveBurner_4', 'open the Cabinet_2', 'close the Cabinet_2', 'open the Drawer_2', 'close the Drawer_2', 'open the Drawer_3', 'close the Drawer_3', 'open the Drawer_4', 'close the Drawer_4', 'open the Drawer_5', 'close the Drawer_5', 'open the Drawer_6', 'close the Drawer_6', 'find a Apple_2', 'find a Apple_3', 'find a Bread_2', 'find a Egg_2', 'find a Egg_3', 'find a Fork_2', 'find a Fork_3', 'find a Knife_2', 'find a Ladle_2', 'find a PepperShaker_2', 'find a PepperShaker_3', 'find a Potato_2', 'find a SaltShaker_2', 'find a SaltShaker_3', 'find a Spoon_2', 'find a Spoon_3']


hab_actions = ['navigate to the cabinet 7',
 'navigate to the cabinet 6',
 'navigate to the cabinet 5',
 'navigate to the cabinet 4',
 'navigate to the refrigerator push point',
 'navigate to the chair 1',
 'navigate to the table 1',
 'navigate to the table 2',
 'navigate to the TV stand',
 'navigate to the sink in the kitchen',
 'navigate to the right counter in the kitchen',
 'navigate to the left counter in the kitchen',
 'navigate to the sofa',
 'navigate to the refrigerator',
 'navigate to the left drawer of the kitchen counter',
 'navigate to the right drawer of the kitchen counter',
 'pick up the ball',
 'pick up the clamp',
 'pick up the hammer',
 'pick up the screwdriver',
 'pick up the padlock',
 'pick up the scissors',
 'pick up the block',
 'pick up the drill',
 'pick up the spatula',
 'pick up the knife',
 'pick up the spoon',
 'pick up the plate',
 'pick up the sponge',
 'pick up the cleanser',
 'pick up the plum',
 'pick up the pear',
 'pick up the peach',
 'pick up the apple',
 'pick up the lemon',
 'pick up the can',
 'pick up the box',
 'pick up the banana',
 'pick up the strawberry',
 'pick up the lego',
 'pick up the rubriks cube',
 'pick up the book',
 'pick up the bowl',
 'pick up the cup',
 'pick up the mug',
 'pick up the orange',
 'pick up the lid',
 'pick up the toy airplane',
 'pick up the wrench',
 'place at the chair 1',
 'place at the table 1',
 'place at the table 2',
 'place at the TV stand',
 'place at the sink in the kitchen',
 'place at the right counter in the kitchen',
 'place at the left counter in the kitchen',
 'place at the sofa',
 'place at the refrigerator',
 'place at the left drawer of the kitchen counter',
 'place at the right drawer of the kitchen counter',
 'open the refrigerator',
 'close the refrigerator',
 'open the cabinet 7',
 'open the cabinet 6',
 'open the cabinet 5',
 'open the cabinet 4',
 'close the cabinet 7',
 'close the cabinet 6',
 'close the cabinet 5',
 'close the cabinet 4']




objs = get_objects(hab_action_types, hab_actions)

print(len(objs))

for obj in sorted(objs):
    print(obj)