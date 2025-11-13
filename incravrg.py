from typing import Type

class IncrAvrg:
    """
    Incremental Average class. <br>
    New value can be "added" via & operator. <br>
    >>> val = IncrAvrg()
    >>> val
    0.0
    >>> val &= 1
    >>> val
    1.0
    >>> val &= 2
    >>> val
    1.5
    >>> val &= 6
    >>> val
    3.0
    """
    
    def __init__(self, value: float = 0.0, count: int = 0):
        self.value = value
        self.count = count

    def __repr__(self):
        return str(self.value)

    def __and__(self, obj: float | int | Type["IncrAvrg"]) -> Type["IncrAvrg"]:
        if type(obj) is IncrAvrg:
            return IncrAvrg(value = self.value + (obj.value - \
                                self.value * obj.count) / (self.count + obj.count), 
                            count = self.count + obj.count)
        else:
            return IncrAvrg(value = self.value + (obj - \
                                self.value) / (self.count + 1),
                            count = self.count + 1)
        
    def __rand__(self, obj: float | int | Type["IncrAvrg"]) -> Type["IncrAvrg"]:
        return self.__and__(obj)
    
    def __eq__(self, obj: float | int | Type["IncrAvrg"]) -> bool:
        if type(obj) is IncrAvrg:
            return self.value == obj.value and self.count == obj.value
        else:
            return self.value == obj
        
    def __ne__(self, obj: float | int | Type["IncrAvrg"]) -> bool:
        return not self.__eq__(obj)
    
    def __float__(self) -> float:
        return self.value
    
    def __int__(self) -> int:
        return int(self.value)
    
    def __format__(self, format_spec):
        return float.__format__(self.value, format_spec)
    