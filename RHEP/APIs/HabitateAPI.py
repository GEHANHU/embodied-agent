"""
HabitateAPI, Compute all possible actions
"""



def open(object: str) -> str:
    """
    <Description>
    Open a object, only valid if the receptacle is closed and the robot is close to the receptacle.
    </Description>
    <Params>
    object: A string representing the receptacle you want to open. (the receptacle can be chosen from: refrigerator, cabinet 4, cabinet 5, cabinet 6, cabinet 7, etc.)
    </Params>
    """
    return f"open the {object}"


def close(object: str) -> str:
    """
    <Description>
    Close a object, only valid if the receptacle is open and the robot is close to the receptacle.
    </Description>
    <Params>
    object: A string representing the receptacle you want to close. (the receptacle can be chosen from: refrigerator, cabinet 4, cabinet 5, cabinet 6, cabinet 7, etc.)
    </Params>
    """
    return f"close the {object}"


def place(position: str) -> str:
    """
    <Description>
    Place the object in your hand on a receptacle. Only valid if the robot is close to the receptacle and is holding an object.
    </Description>
    <Params>
    position: A string representing the position where you want to place the object. (the position can be chosen from: chair 1, table 1, table 2, TV stand, sink in the kitchen, right counter in the kitchen, left counter in the kitchen, sofa, refrigerator, left drawer of the kitchen counter, right drawer of the kitchen counter)
    </Params>
    """
    return f"place at the {position}"


def navigate(position: str) -> str:
    """
    <Description>
    Navifate to a position, so long as the receptacle is present in the scene, you can navigate to it.
    </Description>
    <Params>
    position: A string representing the position you want to go. (the position can be chosen from: chair 1, table 1, table 2, TV stand, sink in the kitchen, right counter in the kitchen, left counter in the kitchen, sofa, refrigerator, left drawer of the kitchen counter, right drawer of the kitchen counter)
    </Params>
    """
    return f"navigate to the {position}"

def pick(object: str) -> str:
    """
    <Description>
    If you close to the object and don't holding another object, and the object is not inside a closed receptacle, you can pick it up.
    </Description>
    <Params>
    object: A string representing the object you can pick up. (the object can be chosen from: lemon, can, box, banana, strawberry, lego, rubriks cube, book, bowl, cup, mug, orange, lid, toy airplane, wrench)
    </Params>
    """
    return f"pick up the {object}"